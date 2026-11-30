"""Storage 接口与 CPU 实现。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..core.device import Device
from ..core.dtype import DType, FLOAT32
from .allocation import Allocation
from .allocator import HOST_ALLOCATOR, HostAllocator


# ---------------------------------------------------------------------------
# 编译器捕获监听点
#
# S1 的 Recorder 需要知道 storage 何时分配、何处被 fill。这里只保留两个
# 极小的监听函数；未安装监听时开销是一次 None 判断。
# ---------------------------------------------------------------------------

_ALLOC_LISTENER = None
_FILL_LISTENER = None


def set_storage_listeners(*, alloc=None, fill=None):
    """安装 storage 监听；返回旧监听，便于上下文管理器恢复。"""
    global _ALLOC_LISTENER, _FILL_LISTENER
    old = (_ALLOC_LISTENER, _FILL_LISTENER)
    _ALLOC_LISTENER = alloc
    _FILL_LISTENER = fill
    return old


def _notify_alloc(storage) -> None:
    if _ALLOC_LISTENER is not None:
        _ALLOC_LISTENER(storage)


def _notify_fill(storage, value, numel) -> None:
    if _FILL_LISTENER is not None:
        _FILL_LISTENER(storage, float(value), int(numel))


class Storage(ABC):
    """一块连续内存。视图共享同一个 Storage 对象。"""

    device: Device
    dtype: DType

    @property
    @abstractmethod
    def nbytes(self) -> int:
        ...

    @abstractmethod
    def data_ptr(self) -> int:
        ...

    @abstractmethod
    def __len__(self) -> int:
        """元素数。"""
        ...


class HostStorage(Storage):
    """CPU 端一维连续 float32 存储。"""

    device = Device.cpu()
    dtype = FLOAT32

    def __init__(self, alloc: Allocation):
        array = alloc.owner
        if not isinstance(array, np.ndarray):
            raise TypeError("HostStorage requires a numpy-backed Allocation")
        if array.dtype != np.float32 or not array.flags.c_contiguous:
            raise TypeError("HostStorage requires contiguous float32 storage")
        self._alloc = alloc
        self._array = array

    @classmethod
    def empty(cls, numel: int, allocator: HostAllocator = HOST_ALLOCATOR) -> "HostStorage":
        if numel < 0:
            raise ValueError(f"numel must be non-negative, got {numel}")
        storage = cls(allocator.allocate(numel * FLOAT32.itemsize))
        _notify_alloc(storage)
        return storage

    @classmethod
    def from_numpy(cls, array: Any) -> "HostStorage":
        array = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
        alloc = Allocation(
            ptr=int(array.ctypes.data),
            nbytes=int(array.nbytes),
            allocator=HOST_ALLOCATOR,
            owner=array,
        )
        storage = cls(alloc)
        _notify_alloc(storage)
        return storage

    @property
    def array(self) -> np.ndarray:
        return self._array

    @property
    def nbytes(self) -> int:
        return int(self._array.nbytes)

    def data_ptr(self) -> int:
        return int(self._alloc.ptr)

    def __len__(self) -> int:
        return int(self._array.size)

    def __repr__(self) -> str:
        return f"HostStorage(numel={len(self)}, nbytes={self.nbytes})"


__all__ = ["Storage", "HostStorage"]
