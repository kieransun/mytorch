"""优化器：in-place 更新参数显存，不产生临时张量。"""

from __future__ import annotations

from typing import Iterable, List

from ..core.device import Device
from ..ops.dispatch import get_backend
from ..tensor.impl_factory import zeros_impl


class Optimizer:
    def __init__(self, params: Iterable, lr: float) -> None:
        self.params = [p for p in params]
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad_()

    def step(self) -> None:
        raise NotImplementedError

    def _grads(self):
        for p in self.params:
            if p.grad is not None:
                yield p


class SGD(Optimizer):
    """带可选 momentum 的 in-place SGD。"""

    def __init__(self, params: Iterable, lr: float = 1e-3, momentum: float = 0.0) -> None:
        super().__init__(params, lr)
        self.momentum = float(momentum)
        self._buffers = (
            [None] * len(self.params) if self.momentum == 0.0 else [None] * len(self.params)
        )

    def step(self) -> None:
        device = self.params[0].device if self.params else Device.cpu()
        backend = get_backend(device)
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            buf = None
            if self.momentum != 0.0:
                if self._buffers[i] is None:
                    self._buffers[i] = zeros_impl(p.shape, device=p.device)
                buf = self._buffers[i]
            backend.sgd_step(
                p._impl, p.grad.contiguous()._impl, self.lr, self.momentum, buf
            )


class Adam(Optimizer):
    """fused in-place Adam：每步只更新 param/m/v 三块显存。"""

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.t = 0
        self._m: List = [None] * len(self.params)
        self._v: List = [None] * len(self.params)

    def step(self) -> None:
        device = self.params[0].device if self.params else Device.cpu()
        backend = get_backend(device)
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            if self._m[i] is None:
                self._m[i] = zeros_impl(p.shape, device=p.device)
                self._v[i] = zeros_impl(p.shape, device=p.device)
            backend.adam_step(
                p._impl,
                p.grad.contiguous()._impl,
                self._m[i],
                self._v[i],
                self.lr,
                self.beta1,
                self.beta2,
                self.eps,
                bc1,
                bc2,
            )

    def state_tensors(self):
        """ckpt 用：返回 (m, v) 张量列表。"""
        return self._m, self._v


__all__ = ["Optimizer", "SGD", "Adam"]
