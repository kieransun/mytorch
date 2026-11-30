"""Embedding：gather 前向 + scatter-add 反向，不建 one-hot。"""

from __future__ import annotations

from ..tensor import Tensor, from_numpy, zeros
from ..autograd.function import Function
from ..core.device import Device
from . import init as init_mod
from .module import Module, Parameter


class EmbeddingFn(Function):
    @staticmethod
    def forward(ctx, weight: Tensor, ids: Tensor) -> Tensor:
        from ..tensor import empty

        ids = ids.contiguous()
        out = empty(ids.shape + (weight.shape[1],), device=weight.device)
        from ..ops.dispatch import get_backend

        get_backend(weight.device).gather(out._impl, weight._impl, ids._impl)
        ctx.save_for_backward(ids, weight.shape, weight.device)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        from ..ops.dispatch import get_backend

        ids, weight_shape, device = ctx.saved_tensors
        dw = zeros(weight_shape, device=device)
        get_backend(device).scatter_add(
            dw._impl, ids._impl, grad.contiguous()._impl
        )
        return (dw, None)


class Embedding(Module):
    """ids 是 float32 张量，元素为整数索引（首期只支持 float32）。"""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        device: Device = Device.cpu(),
        std: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.weight = Parameter(
            from_numpy(
                init_mod.normal((num_embeddings, embedding_dim), std), device=device
            )
        )

    def forward(self, ids: Tensor) -> Tensor:
        return EmbeddingFn.apply(self.weight, ids)

    def __repr__(self) -> str:
        return (
            f"Embedding({self.num_embeddings}, {self.embedding_dim})"
        )


__all__ = ["Embedding", "EmbeddingFn"]
