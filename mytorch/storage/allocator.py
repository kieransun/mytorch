"""分配器接口与 CPU 实现。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from ..core.dtype import FLOAT32
from .allocation import Allocation


class Allocator(ABC):
    """按字节分配/释放的分配器接口。

    CUDA 实现使用 ``cudaMallocAsync/cudaFreeAsync``；
    CPU 实现直接使用 numpy。
    """

    @abstractmethod
    def allocate(self, nbytes: int, stream: Optional[int] = None) -> Allocation:
        ...

    @abstractmethod
    def free(self, alloc: Allocation) -> None:
        ...

    def trim(self, keep_bytes: int = 0) -> None:
        """释放缓存；CPU 实现为空操作。"""
        del keep_bytes

    def stats(self) -> Dict[str, Any]:
        return {}


class HostAllocator(Allocator):
    """CPU 分配器：通过 numpy 持有内存。"""

    def __init__(self) -> None:
        self._alloc_calls = 0
        self._free_calls = 0
        self._bytes = 0

    def allocate(self, nbytes: int, stream: Optional[int] = None) -> Allocation:
        if nbytes < 0 or nbytes % FLOAT32.itemsize != 0:
            raise ValueError(
                f"nbytes must be a non-negative multiple of {FLOAT32.itemsize}, "
                f"got {nbytes}"
            )
        del stream
        array = np.empty(nbytes // FLOAT32.itemsize, dtype=np.float32)
        self._alloc_calls += 1
        self._bytes += nbytes
        return Allocation(
            ptr=int(array.ctypes.data),
            nbytes=nbytes,
            allocator=self,
            owner=array,
        )

    def free(self, alloc: Allocation) -> None:
        self._free_calls += 1
        self._bytes -= alloc.nbytes
        alloc.owner = None

    def stats(self) -> Dict[str, Any]:
        return {
            "alloc_calls": self._alloc_calls,
            "free_calls": self._free_calls,
            "bytes": self._bytes,
        }


HOST_ALLOCATOR = HostAllocator()
