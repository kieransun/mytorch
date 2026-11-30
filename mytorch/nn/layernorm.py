"""LayerNorm：fused fw/bw。"""

from __future__ import annotations

from ..tensor import Tensor, empty, from_numpy, zeros
from ..autograd.function import Function
from ..core.device import Device
from ..ops.dispatch import get_backend
from . import init as init_mod
from .module import Module, Parameter


class LayerNormFn(Function):
    @staticmethod
    def forward(ctx, x: Tensor, gamma: Tensor, beta: Tensor, eps: float) -> Tensor:
        x = x.contiguous()
        rows = x.numel // x.shape[-1]
        out = empty(x.shape, device=x.device)
        var = empty((rows,), device=x.device)
        mean = empty((rows,), device=x.device)
        get_backend(x.device).layernorm_fw(
            out._impl, var._impl, mean._impl, x._impl, gamma._impl, beta._impl, eps
        )
        ctx.save_for_backward(x, gamma, mean, var, eps)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        x, gamma, mean, var, eps = ctx.saved_tensors
        dx = empty(x.shape, device=x.device)
        dgamma = zeros(gamma.shape, device=x.device)
        dbeta = zeros(gamma.shape, device=x.device)
        get_backend(x.device).layernorm_bw(
            dx._impl,
            dgamma._impl,
            dbeta._impl,
            grad.contiguous()._impl,
            x._impl,
            gamma._impl,
            mean._impl,
            var._impl,
            eps,
        )
        return (dx, dgamma, dbeta)


class LayerNorm(Module):
    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-5,
        device: Device = Device.cpu(),
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = Parameter(from_numpy(init_mod.uniform((dim,), 1.0, 1.0), device=device))
        self.bias = Parameter(from_numpy(init_mod.zeros((dim,)), device=device))

    def forward(self, x: Tensor) -> Tensor:
        return LayerNormFn.apply(x, self.weight, self.bias, self.eps)

    def __repr__(self) -> str:
        return f"LayerNorm({self.dim}, eps={self.eps})"


__all__ = ["LayerNorm", "LayerNormFn"]
