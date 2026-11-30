"""Linear：x @ W + b（与 GPT-2 一致，权重布局 (in, out)）。"""

from __future__ import annotations

from ..tensor import Tensor, from_numpy
from ..core.device import Device
from . import init as init_mod
from .module import Module, Parameter


class Linear(Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        device: Device = Device.cpu(),
        std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = Parameter(
            from_numpy(init_mod.normal((in_features, out_features), std), device=device)
        )
        self.bias = (
            Parameter(from_numpy(init_mod.zeros((out_features,)), device=device))
            if bias
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )


__all__ = ["Linear"]
