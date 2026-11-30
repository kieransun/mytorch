"""Tensor：TensorImpl + AutogradMeta。"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..core.device import Device
from ..core.dtype import DType
from ..core.error import DeviceError, ShapeError
from ..core.shape import broadcast_shape, normalize_shape, prod
from .impl import TensorImpl
from .op_registry import apply_op, apply_raw_op


_BACKWARD_IMPL: Optional[Callable] = None


def set_backward_impl(fn: Callable) -> None:
    """由 autograd 注入反向引擎；Tensor 层不 import engine。"""
    global _BACKWARD_IMPL
    _BACKWARD_IMPL = fn


def _as_shape_args(shape) -> tuple[int, ...]:
    """把 view(2, 3) / view((2, 3)) 统一成 tuple。"""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(int(s) for s in shape[0])
    return tuple(int(s) for s in shape)


def _resolve_shape(shape: tuple[int, ...], numel: int) -> tuple[int, ...]:
    """支持 reshape(-1, ...) 的推断（与 torch 一致）。"""
    if -1 not in shape:
        return shape
    if shape.count(-1) > 1:
        raise ShapeError(f"only one dimension can be -1, got {shape}")
    known = 1
    for size in shape:
        if size == -1:
            continue
        if size < 0:
            raise ShapeError(f"shape must be non-negative, got {shape}")
        known *= size
    if known == 0 or numel % known != 0:
        raise ShapeError(f"cannot reshape {numel} elements into {shape}")
    return tuple(numel // known if size == -1 else size for size in shape)


class Tensor:
    """带 autograd 元数据的张量。

    Device 是张量属性；支持 CPU 与 cuda:0。
    """

    __slots__ = ("_impl", "requires_grad", "grad", "grad_fn", "is_leaf")

    # 定义了 __eq__ 之后 Python 会把 __hash__ 置 None；张量仍然按身份可哈希。
    __hash__ = object.__hash__

    def __init__(
        self,
        impl: TensorImpl,
        *,
        requires_grad: bool = False,
        is_leaf: bool = True,
        grad_fn=None,
    ):
        self._impl = impl
        self.requires_grad = bool(requires_grad)
        self.grad: Optional["Tensor"] = None
        self.grad_fn = grad_fn
        self.is_leaf = bool(is_leaf)

    @classmethod
    def _from_impl(
        cls,
        impl: TensorImpl,
        *,
        requires_grad: bool = False,
        is_leaf: bool = True,
        grad_fn=None,
    ) -> "Tensor":
        return cls(
            impl,
            requires_grad=requires_grad,
            is_leaf=is_leaf,
            grad_fn=grad_fn,
        )

    # ---- 属性 ----
    @property
    def shape(self) -> tuple[int, ...]:
        return self._impl.shape

    @property
    def device(self) -> Device:
        return self._impl.device

    @property
    def dtype(self) -> DType:
        return self._impl.dtype

    @property
    def ndim(self) -> int:
        return self._impl.ndim

    @property
    def numel(self) -> int:
        return self._impl.numel

    def is_contiguous(self) -> bool:
        return self._impl.is_contiguous()

    # ---- autograd 元数据 ----
    def requires_grad_(self, flag: bool = True) -> "Tensor":
        if not self.is_leaf:
            raise RuntimeError(
                "requires_grad_ can only be called on leaf tensors; "
                "call detach() first"
            )
        self.requires_grad = bool(flag)
        if not flag:
            self.grad_fn = None
            self.grad = None
        return self

    def detach(self) -> "Tensor":
        return Tensor._from_impl(self._impl, requires_grad=False, is_leaf=True)

    def zero_grad_(self) -> None:
        self.grad = None

    def backward(
        self,
        grad: Optional["Tensor"] = None,
        *,
        retain_graph: bool = False,
    ) -> None:
        if _BACKWARD_IMPL is None:
            raise RuntimeError(
                "autograd engine is not installed; import mytorch.autograd first"
            )
        _BACKWARD_IMPL(self, grad, retain_graph=retain_graph)

    # ---- 边界 ----
    def to_numpy(self) -> np.ndarray:
        """显式边界：返回 host numpy 副本。"""
        if self.device.is_cpu:
            return np.array(self._impl.numpy_view(), copy=True)

        from .grad_mode import no_grad

        with no_grad():
            source = self if self._impl.is_contiguous() else self.contiguous()
        return apply_raw_op("to_numpy", source)

    def numpy(self) -> np.ndarray:
        if not self.device.is_cpu:
            raise DeviceError("numpy() is only available on CPU; call .to('cpu') first")
        return self.to_numpy()

    def item(self) -> float:
        if self.numel != 1:
            raise ValueError(f"item() requires numel == 1, got {self.numel}")
        return float(self.to_numpy().reshape(-1)[0])

    def to(self, device) -> "Tensor":
        """显式 device 搬运。接受 Device 或 "cpu" / "cuda" / "cuda:0"。"""
        if isinstance(device, str):
            kind, _, index = device.partition(":")
            device = Device(kind, int(index) if index else 0)
        if not isinstance(device, Device):
            raise TypeError(f"to() expects a Device or str, got {type(device)!r}")
        if device == self.device:
            return self
        return apply_op("to_device", self, device)

    # ---- 视图 ----
    def contiguous(self) -> "Tensor":
        if self._impl.is_contiguous():
            return self
        return apply_op("copy", self)

    def view(self, *shape) -> "Tensor":
        return apply_op("view", self, _resolve_shape(_as_shape_args(shape), self.numel))

    def reshape(self, *shape) -> "Tensor":
        """连续时等价于 view；否则先 contiguous 再 view。支持 -1 推断。"""
        target = _resolve_shape(_as_shape_args(shape), self.numel)
        if self._impl.is_contiguous():
            return self.view(target)
        return self.contiguous().view(target)

    def permute(self, *order) -> "Tensor":
        if len(order) == 1 and isinstance(order[0], (tuple, list)):
            order = tuple(int(i) for i in order[0])
        else:
            order = tuple(int(i) for i in order)
        return apply_op("permute", self, order)

    def __getitem__(self, index) -> "Tensor":
        """基础索引：int 与正步长 slice；返回零拷贝视图（带 autograd）。"""
        if isinstance(index, Tensor):
            raise TypeError("Tensor cannot be used as an index")
        parts = index if isinstance(index, tuple) else (index,)
        for part in parts:
            if isinstance(part, bool) or not isinstance(part, (int, slice)):
                raise TypeError(
                    f"unsupported index type: {type(part).__name__}; "
                    "only int and slice are supported"
                )
        return apply_op("slice", self, index)

    # ---- 归约 ----
    def sum(self, dim: Optional[int] = None, keepdim: bool = False) -> "Tensor":
        if dim is None:
            flat = self if self.ndim == 1 else self.contiguous().view(self.numel)
            # 全归约返回 0-d（与 numpy/torch 一致），避免下游按 (1,) 广播
            return apply_op("sum", flat, 0, False)
        if not -self.ndim <= dim < self.ndim:
            raise ShapeError(f"dim {dim} out of range for ndim {self.ndim}")
        if dim < 0:
            dim += self.ndim
        return apply_op("sum", self, dim, keepdim)

    def argmax(self) -> "Tensor":
        """沿最后一维取 argmax，返回 shape = shape[:-1] 的 float32 索引张量。"""
        if self.ndim < 1:
            raise ShapeError("argmax requires at least 1 dim")
        return apply_raw_op("argmax", self)

    # ---- 逐元素 ----
    def relu(self) -> "Tensor":
        return apply_op("relu", self)

    def exp(self) -> "Tensor":
        return apply_op("exp", self)

    def log(self) -> "Tensor":
        return apply_op("log", self)

    def tanh(self) -> "Tensor":
        return apply_op("tanh", self)

    def sigmoid(self) -> "Tensor":
        return apply_op("sigmoid", self)

    def gelu(self) -> "Tensor":
        return apply_op("gelu", self)

    # ---- 比较（不可微，不进图）----
    def _compare(self, other, op_name: str):
        try:
            rhs = self._coerce(other)
        except (TypeError, ValueError, DeviceError):
            return NotImplemented
        return apply_raw_op(op_name, self, rhs)

    def __eq__(self, other) -> "Tensor":
        return self._compare(other, "eq")

    def __ne__(self, other) -> "Tensor":
        return self._compare(other, "ne")

    # ---- 标量/张量转换 ----
    def _coerce(self, value) -> "Tensor":
        if isinstance(value, Tensor):
            if value.device != self.device:
                raise DeviceError(
                    f"device mismatch: {self.device} vs {value.device}; "
                    "call .to(device) explicitly"
                )
            return value
        from .factory import full

        return full((), float(value), device=self.device)

    # ---- 算术 ----
    def __add__(self, other) -> "Tensor":
        return apply_op("add", self, self._coerce(other))

    def __radd__(self, other) -> "Tensor":
        return self + other

    def __sub__(self, other) -> "Tensor":
        return apply_op("sub", self, self._coerce(other))

    def __rsub__(self, other) -> "Tensor":
        return apply_op("sub", self._coerce(other), self)

    def __mul__(self, other) -> "Tensor":
        return apply_op("mul", self, self._coerce(other))

    def __rmul__(self, other) -> "Tensor":
        return self * other

    def __truediv__(self, other) -> "Tensor":
        return apply_op("div", self, self._coerce(other))

    def __rtruediv__(self, other) -> "Tensor":
        return apply_op("div", self._coerce(other), self)

    def __neg__(self) -> "Tensor":
        return apply_op("neg", self)

    def __pow__(self, other) -> "Tensor":
        if isinstance(other, Tensor):
            raise NotImplementedError("tensor exponent is not implemented; pass a scalar")
        return apply_op("pow_scalar", self, float(other))

    def __matmul__(self, other) -> "Tensor":
        if not isinstance(other, Tensor):
            raise TypeError("matmul expects a Tensor on the right-hand side")
        if other.device != self.device:
            raise DeviceError(f"device mismatch: {self.device} vs {other.device}")
        return apply_op("matmul", self, other)

    # ---- 内部 ----
    def _broadcast_to(self, shape) -> "Tensor":
        shape = normalize_shape(shape)
        if shape == self.shape:
            return self
        if shape == () and self.numel == 1:
            return self.view(())
        if broadcast_shape(self.shape, shape) != shape:
            raise ShapeError(
                f"cannot broadcast tensor shape {self.shape} to {shape}"
            )
        return apply_raw_op("broadcast_to", self, shape)

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self.shape}, device={self.device}, dtype={self.dtype}, "
            f"requires_grad={self.requires_grad})"
        )

    def __bool__(self) -> bool:
        raise RuntimeError(
            "truth value of a Tensor is ambiguous; use .item(), .sum().item(), "
            "or compare via to_numpy()"
        )


__all__ = ["Tensor"]
