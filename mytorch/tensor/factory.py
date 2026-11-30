"""Tensor 工厂：返回带 autograd 元数据的 Tensor。"""

from __future__ import annotations

from typing import Any, Sequence

from ..core.device import Device
from ..core.dtype import DType, FLOAT32
from .impl_factory import (
    empty_impl,
    from_numpy_impl,
    full_impl,
    randn_impl,
    zeros_impl,
)
from .tensor import Tensor


def empty(
    shape: Sequence[int],
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> Tensor:
    return Tensor._from_impl(empty_impl(shape, device=device, dtype=dtype))


def zeros(
    shape: Sequence[int],
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> Tensor:
    return Tensor._from_impl(zeros_impl(shape, device=device, dtype=dtype))


def full(
    shape: Sequence[int],
    value: float,
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> Tensor:
    return Tensor._from_impl(
        full_impl(shape, value, device=device, dtype=dtype)
    )


def from_numpy(
    array: Any,
    *,
    device: Device = Device.cpu(),
    requires_grad: bool = False,
) -> Tensor:
    impl = from_numpy_impl(array, device=device)
    return Tensor._from_impl(impl, requires_grad=requires_grad, is_leaf=True)


def tensor(
    data: Any,
    *,
    device: Device = Device.cpu(),
    requires_grad: bool = False,
) -> Tensor:
    return from_numpy(data, device=device, requires_grad=requires_grad)


def randn(
    shape: Sequence[int],
    *,
    device: Device = Device.cpu(),
    requires_grad: bool = False,
) -> Tensor:
    impl = randn_impl(shape, device=device)
    return Tensor._from_impl(impl, requires_grad=requires_grad, is_leaf=True)


__all__ = ["empty", "zeros", "full", "from_numpy", "tensor", "randn"]
