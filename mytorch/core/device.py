"""设备描述。设备是张量的属性，不是进程级全局模式。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Device:
    """逻辑设备。

    - CPU: ``Device("cpu")`` 或 ``Device.cpu()``
    - CUDA: ``Device("cuda", 0)`` 或 ``Device.cuda(0)``
    """

    kind: str
    index: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("cpu", "cuda"):
            raise ValueError(f"unsupported device kind: {self.kind!r}")
        if self.index < 0:
            raise ValueError(f"device index must be >= 0, got {self.index}")
        if self.kind == "cpu" and self.index != 0:
            raise ValueError("cpu device index must be 0")

    @classmethod
    def cpu(cls) -> "Device":
        return cls("cpu", 0)

    @classmethod
    def cuda(cls, index: int = 0) -> "Device":
        return cls("cuda", index)

    @property
    def is_cpu(self) -> bool:
        return self.kind == "cpu"

    @property
    def is_cuda(self) -> bool:
        return self.kind == "cuda"

    def __str__(self) -> str:
        return "cpu" if self.kind == "cpu" else f"cuda:{self.index}"
