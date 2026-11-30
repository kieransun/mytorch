"""数据类型。首期只支持 float32。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DType:
    name: str
    itemsize: int

    @classmethod
    def float32(cls) -> "DType":
        return FLOAT32

    def __str__(self) -> str:
        return self.name


FLOAT32 = DType("float32", 4)
