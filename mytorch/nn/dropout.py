"""Dropout：mask 在 device 上生成，不落 host。"""

from __future__ import annotations

import random

from ..tensor import Tensor, empty
from ..autograd.function import Function
from ..ops.dispatch import get_backend
from .module import Module

_seed_source = random.Random(0)


def next_seed() -> int:
    return _seed_source.getrandbits(31)


class DropoutFn(Function):
    @staticmethod
    def forward(ctx, x: Tensor, p: float, seed: int) -> Tensor:
        x = x.contiguous()
        out = empty(x.shape, device=x.device)
        get_backend(x.device).dropout_fw(out._impl, x._impl, p, seed)
        ctx.save_for_backward(p, seed, x.shape, x.device)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        from ..tensor import empty as make_empty

        p, seed, shape, device = ctx.saved_tensors
        grad = grad.contiguous()
        out = make_empty(shape, device=device)
        get_backend(device).dropout_bw(out._impl, grad._impl, p, seed)
        return (out,)


class Dropout(Module):
    def __init__(self, p: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        return DropoutFn.apply(x, self.p, next_seed())

    def __repr__(self) -> str:
        return f"Dropout(p={self.p})"


__all__ = ["Dropout", "DropoutFn", "next_seed"]
