"""按 device 分发到具体 backend。没有全局默认 backend。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Protocol

from ..core.device import Device

if TYPE_CHECKING:
    from ..tensor.impl import TensorImpl


class Backend(Protocol):
    def map(self, out: "TensorImpl", inp: "TensorImpl", op_id: int) -> None:
        ...

    def zip(
        self,
        out: "TensorImpl",
        a: "TensorImpl",
        b: "TensorImpl",
        op_id: int,
    ) -> None:
        ...

    def reduce(
        self,
        out: "TensorImpl",
        inp: "TensorImpl",
        dim: int,
        op_id: int,
    ) -> None:
        ...

    def matmul(
        self,
        out: "TensorImpl",
        a: "TensorImpl",
        b: "TensorImpl",
    ) -> None:
        ...

    def broadcast_to(self, out: "TensorImpl", inp: "TensorImpl") -> None:
        ...

    def pow_scalar(
        self,
        out: "TensorImpl",
        inp: "TensorImpl",
        scalar: float,
    ) -> None:
        ...

    def pow_scalar_back(
        self,
        out: "TensorImpl",
        inp: "TensorImpl",
        grad: "TensorImpl",
        scalar: float,
    ) -> None:
        ...

    def dropout_fw(
        self,
        out: "TensorImpl",
        inp: "TensorImpl",
        p: float,
        seed: int,
        seed_ptr: int = 0,
    ) -> None:
        ...

    def dropout_bw(
        self,
        out: "TensorImpl",
        grad: "TensorImpl",
        p: float,
        seed: int,
        seed_ptr: int = 0,
    ) -> None:
        ...

    def layernorm_fw(
        self,
        out: "TensorImpl",
        var: "TensorImpl",
        mean: "TensorImpl",
        inp: "TensorImpl",
        gamma: "TensorImpl",
        beta: "TensorImpl",
        eps: float,
    ) -> None:
        ...

    def layernorm_bw(
        self,
        dx: "TensorImpl",
        dgamma: "TensorImpl",
        dbeta: "TensorImpl",
        grad: "TensorImpl",
        inp: "TensorImpl",
        gamma: "TensorImpl",
        mean: "TensorImpl",
        var: "TensorImpl",
        eps: float,
    ) -> None:
        ...

    def attn_softmax_fw(
        self, out: "TensorImpl", inp: "TensorImpl", mask_future: bool
    ) -> None:
        ...

    def attn_softmax_bw(
        self, dx: "TensorImpl", softmax_out: "TensorImpl", grad: "TensorImpl"
    ) -> None:
        ...

    # ---- 模型层 ----
    def gather(
        self, out: "TensorImpl", weight: "TensorImpl", ids: "TensorImpl"
    ) -> None:
        ...

    def scatter_add(
        self, dw: "TensorImpl", ids: "TensorImpl", grad: "TensorImpl"
    ) -> None:
        ...

    def cross_entropy_fw(
        self,
        loss: "TensorImpl",
        logits: "TensorImpl",
        targets: "TensorImpl",
        rows: int,
        cols: int,
        scale: float,
        weights=None,
        denom=None,
    ) -> None:
        ...

    def cross_entropy_bw(
        self,
        dx: "TensorImpl",
        logits: "TensorImpl",
        targets: "TensorImpl",
        rows: int,
        cols: int,
        scale: float,
        weights=None,
        denom=None,
    ) -> None:
        ...

    def argmax(
        self, out: "TensorImpl", inp: "TensorImpl", rows: int, cols: int
    ) -> None:
        ...

    def sgd_step(
        self, param: "TensorImpl", grad: "TensorImpl", lr: float,
        momentum: float, buf,
    ) -> None:
        ...

    def adam_step(
        self,
        param: "TensorImpl",
        grad: "TensorImpl",
        exp_avg: "TensorImpl",
        exp_avg_sq: "TensorImpl",
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        bc1: float,
        bc2: float,
    ) -> None:
        ...


_BACKENDS: Dict[str, Backend] = {}


def register_backend(device: Device, backend: Backend) -> None:
    _BACKENDS[device.kind] = backend


def get_backend(device: Device) -> Backend:
    backend = _BACKENDS.get(device.kind)
    if backend is not None:
        return backend
    if device.kind == "cpu":
        from .cpu.backend import CpuBackend

        backend = CpuBackend()
        _BACKENDS["cpu"] = backend
        return backend
    if device.kind == "cuda":
        from .cuda.backend import CudaBackend

        backend = CudaBackend()
        _BACKENDS["cuda"] = backend
        return backend
    raise NotImplementedError(f"no backend registered for device {device}")


__all__ = ["Backend", "register_backend", "get_backend"]
