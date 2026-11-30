"""多头因果自注意力：融合 softmax（device 侧 mask） + dropout。"""

from __future__ import annotations

import math

from ..tensor import Tensor, empty, from_numpy
from ..autograd.function import Function
from ..core.device import Device
from ..ops.dispatch import get_backend
from . import init as init_mod
from .dropout import Dropout
from .linear import Linear
from .module import Module, Parameter


class SoftmaxFn(Function):
    """对最后一维做 softmax；mask_future 时屏蔽上三角。"""

    @staticmethod
    def forward(ctx, scores: Tensor, mask_future: bool) -> Tensor:
        scores = scores.contiguous()
        out = empty(scores.shape, device=scores.device)
        get_backend(scores.device).attn_softmax_fw(
            out._impl, scores._impl, bool(mask_future)
        )
        ctx.save_for_backward(out, scores.shape, scores.device)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        out, shape, device = ctx.saved_tensors
        dx = empty(shape, device=device)
        get_backend(device).attn_softmax_bw(
            dx._impl, out._impl, grad.contiguous()._impl
        )
        return (dx, None)


class MultiHeadAttention(Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.1,
        causal: bool = True,
        device: Device = Device.cpu(),
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.causal = bool(causal)
        self.scale = float(1.0 / math.sqrt(self.head_dim))
        self.q_proj = Linear(d_model, d_model, device=device)
        self.k_proj = Linear(d_model, d_model, device=device)
        self.v_proj = Linear(d_model, d_model, device=device)
        self.out_proj = Linear(d_model, d_model, device=device)
        self.attn_dropout = Dropout(dropout)
        self.resid_dropout = Dropout(dropout)

    def _split(self, x: Tensor, b: int, t: int) -> Tensor:
        return (
            x.reshape(b, t, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
            .reshape(b * self.n_heads, t, self.head_dim)
        )

    def _merge(self, x: Tensor, b: int, t: int) -> Tensor:
        return (
            x.reshape(b, self.n_heads, t, self.head_dim)
            .permute(0, 2, 1, 3)
            .reshape(b, t, self.d_model)
        )

    def forward(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        if c != self.d_model:
            raise ValueError(f"expected last dim {self.d_model}, got {c}")
        q = self._split(self.q_proj(x), b, t)
        k = self._split(self.k_proj(x), b, t)
        v = self._split(self.v_proj(x), b, t)

        scores = (q @ k.permute(0, 2, 1)) * self.scale
        probs = SoftmaxFn.apply(scores, self.causal)
        probs = self.attn_dropout(probs)

        ctx = self._merge(probs @ v, b, t)
        return self.resid_dropout(self.out_proj(ctx))

    def __repr__(self) -> str:
        return (
            f"MultiHeadAttention(d_model={self.d_model}, n_heads={self.n_heads}, "
            f"causal={self.causal})"
        )


__all__ = ["MultiHeadAttention", "SoftmaxFn"]
