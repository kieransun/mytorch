"""TensorImpl：存储 + 布局，不含 autograd 与 backend。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.error import ShapeError
from ..core.shape import (
    Shape,
    Strides,
    broadcast_shape,
    is_contiguous,
    normalize_shape,
    prod,
    strides_from_shape,
)
from ..storage.storage import HostStorage, Storage


class TensorImpl:
    """一个张量的值语义：storage + offset + shape + strides。"""

    __slots__ = ("storage", "offset", "shape", "strides")

    def __init__(
        self,
        storage: Storage,
        shape: Sequence[int],
        strides: Sequence[int] | None = None,
        offset: int = 0,
    ):
        shape = normalize_shape(shape)
        if strides is None:
            strides = strides_from_shape(shape)
        strides = tuple(int(s) for s in strides)
        if len(shape) != len(strides):
            raise ShapeError("shape and strides must have the same length")
        if offset < 0:
            raise ShapeError(f"offset must be non-negative, got {offset}")
        if any(s < 0 for s in strides):
            raise ShapeError(f"negative strides are not supported: {strides}")

        total = prod(shape)
        if total > 0:
            max_position = offset + sum(
                (size - 1) * stride for size, stride in zip(shape, strides)
            )
            if max_position >= len(storage):
                raise ShapeError(
                    f"tensor view out of bounds: max_position={max_position}, "
                    f"storage={len(storage)}"
                )
        elif offset > len(storage):
            raise ShapeError(
                f"empty tensor offset out of bounds: {offset} > {len(storage)}"
            )

        self.storage = storage
        self.offset = int(offset)
        self.shape: Shape = shape
        self.strides: Strides = strides

    @property
    def device(self):
        return self.storage.device

    @property
    def dtype(self):
        return self.storage.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return prod(self.shape)

    def is_contiguous(self) -> bool:
        return is_contiguous(self.shape, self.strides)

    def view(self, shape: Sequence[int]) -> "TensorImpl":
        shape = normalize_shape(shape)
        if prod(shape) != self.numel:
            raise ShapeError(
                f"cannot view shape {self.shape} (numel={self.numel}) as {shape}"
            )
        if not self.is_contiguous():
            raise ShapeError("view requires a contiguous tensor")
        return TensorImpl(self.storage, shape, strides_from_shape(shape), self.offset)

    def permute(self, order: Sequence[int]) -> "TensorImpl":
        order = tuple(int(i) for i in order)
        if len(order) != self.ndim or sorted(order) != list(range(self.ndim)):
            raise ShapeError(f"invalid permutation {order} for shape {self.shape}")
        shape = tuple(self.shape[i] for i in order)
        strides = tuple(self.strides[i] for i in order)
        return TensorImpl(self.storage, shape, strides, self.offset)

    def slice(self, index) -> "TensorImpl":
        """基础切片：int 与正步长 slice。返回零拷贝视图。"""
        if not isinstance(index, tuple):
            index = (index,)
        if len(index) > self.ndim:
            raise IndexError(f"too many indices for tensor of dimension {self.ndim}")

        parts = list(index) + [slice(None)] * (self.ndim - len(index))
        offset = self.offset
        new_shape: list[int] = []
        new_strides: list[int] = []

        for size, stride, part in zip(self.shape, self.strides, parts):
            if isinstance(part, int):
                idx = part + size if part < 0 else part
                if not 0 <= idx < size:
                    raise IndexError(f"index {part} out of range for size {size}")
                offset += idx * stride
            elif isinstance(part, slice):
                start, stop, step = part.indices(size)
                if step <= 0:
                    raise NotImplementedError("only positive slice steps are supported")
                length = max(0, (stop - start + step - 1) // step)
                offset += start * stride
                new_shape.append(length)
                new_strides.append(stride * step)
            else:
                raise TypeError(f"unsupported index type: {type(part)!r}")

        return TensorImpl(self.storage, tuple(new_shape), tuple(new_strides), offset)

    def numpy_view(self) -> np.ndarray:
        """CPU 端的零拷贝 numpy 视图。"""
        if not isinstance(self.storage, HostStorage):
            raise TypeError("numpy_view is only available for HostStorage")
        base = self.storage.array
        if self.numel == 0:
            return base[self.offset : self.offset].reshape(self.shape)
        if self.is_contiguous():
            return base[self.offset : self.offset + self.numel].reshape(self.shape)
        return np.lib.stride_tricks.as_strided(
            base[self.offset :],
            shape=self.shape,
            strides=tuple(s * base.itemsize for s in self.strides),
        )

    def __repr__(self) -> str:
        return (
            f"TensorImpl(shape={self.shape}, strides={self.strides}, "
            f"offset={self.offset}, device={self.device})"
        )


__all__ = ["TensorImpl"]
