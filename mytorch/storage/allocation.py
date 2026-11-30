"""显存/内存分配句柄。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class Allocation:
    """一块已分配内存的句柄。

    - ``ptr``: 起始地址（CPU 为 numpy 的 data 指针，CUDA 为 device ptr）
    - ``nbytes``: 字节数
    - ``allocator``: 负责释放它的分配器
    - ``owner``: 宿主对象（HostStorage 用 numpy 数组持有；CUDA 可放 stream 信息）
    """

    ptr: int
    nbytes: int
    allocator: Any
    owner: Optional[Any] = None
    stream: Optional[int] = None

    def __repr__(self) -> str:
        return (
            f"Allocation(ptr=0x{self.ptr:x}, nbytes={self.nbytes}, "
            f"stream={self.stream})"
        )
