"""张量创建：返回 TensorImpl，不依赖 autograd。

CPU 使用 HostStorage；CUDA 使用 CudaStorage + cudaMallocAsync。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core.device import Device
from ..core.dtype import DType, FLOAT32
from ..core.error import DeviceError
from ..core.shape import normalize_shape, prod, strides_from_shape
from ..storage.storage import HostStorage
from .impl import TensorImpl


def _check_device(device: Device, dtype: DType) -> None:
    if dtype != FLOAT32:
        raise NotImplementedError(f"only float32 is supported, got {dtype}")
    if device.is_cuda and device.index != 0:
        raise NotImplementedError("only cuda:0 is supported")
    if not (device.is_cpu or device.is_cuda):
        raise DeviceError(f"unsupported device: {device}")


def _empty_storage(device: Device, numel: int):
    if device.is_cpu:
        return HostStorage.empty(numel)
    from ..storage.cuda import CudaStorage

    return CudaStorage.allocate(device, numel)


def _fill_storage(device: Device, storage, value: float, numel: int) -> None:
    if numel == 0:
        return
    if device.is_cpu:
        storage.array.fill(np.float32(value))
        from ..storage.storage import _notify_fill

        _notify_fill(storage, value, numel)
        return
    storage.fill(float(value), numel)


def empty_impl(
    shape: Sequence[int],
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> TensorImpl:
    _check_device(device, dtype)
    shape = normalize_shape(shape)
    storage = _empty_storage(device, prod(shape))
    return TensorImpl(storage, shape)


def zeros_impl(
    shape: Sequence[int],
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> TensorImpl:
    _check_device(device, dtype)
    shape = normalize_shape(shape)
    numel = prod(shape)
    storage = _empty_storage(device, numel)
    _fill_storage(device, storage, 0.0, numel)
    return TensorImpl(storage, shape)


def full_impl(
    shape: Sequence[int],
    value: float,
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> TensorImpl:
    _check_device(device, dtype)
    shape = normalize_shape(shape)
    numel = prod(shape)
    storage = _empty_storage(device, numel)
    _fill_storage(device, storage, float(value), numel)
    return TensorImpl(storage, shape)


def from_numpy_impl(
    array: Any,
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> TensorImpl:
    _check_device(device, dtype)
    # 保留 0-d：np.ascontiguousarray 会把标量提升成 (1,)
    array = np.asarray(array, dtype=np.float32)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    shape = tuple(int(s) for s in array.shape)
    numel = prod(shape)

    if device.is_cpu:
        storage = HostStorage.from_numpy(array.reshape(-1))
    else:
        from ..storage.cuda import CudaStorage

        storage = CudaStorage.allocate(device, numel)
        if numel:
            storage.copy_from_numpy(array.reshape(-1))

    return TensorImpl(storage, shape, strides_from_shape(shape))


def randn_impl(
    shape: Sequence[int],
    *,
    device: Device = Device.cpu(),
    dtype: DType = FLOAT32,
) -> TensorImpl:
    _check_device(device, dtype)
    shape = normalize_shape(shape)
    array = np.random.standard_normal(size=shape).astype(np.float32)

    if device.is_cpu:
        storage = HostStorage.from_numpy(array.reshape(-1))
        return TensorImpl(storage, shape, strides_from_shape(shape))

    # host 生成 + H2D（device RNG 尚未实现）
    return from_numpy_impl(array, device=device, dtype=dtype)


__all__ = [
    "empty_impl",
    "zeros_impl",
    "full_impl",
    "from_numpy_impl",
    "randn_impl",
]
