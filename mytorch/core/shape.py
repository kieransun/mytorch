"""形状与步长工具。纯函数，不依赖 storage 或 backend。"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .error import ShapeError

Shape = tuple[int, ...]
Strides = tuple[int, ...]


def normalize_shape(shape: Iterable[int]) -> Shape:
    result = tuple(int(s) for s in shape)
    if any(s < 0 for s in result):
        raise ShapeError(f"shape must be non-negative, got {result}")
    return result


def prod(shape: Sequence[int]) -> int:
    return int(math.prod(shape))


def numel(shape: Sequence[int]) -> int:
    return prod(shape)


def strides_from_shape(shape: Sequence[int]) -> Strides:
    shape = normalize_shape(shape)
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def broadcast_shape(a: Sequence[int], b: Sequence[int]) -> Shape:
    a = normalize_shape(a)
    b = normalize_shape(b)
    rank = max(len(a), len(b))
    result: list[int] = []
    for i in range(rank):
        da = a[len(a) - rank + i] if i >= rank - len(a) else 1
        db = b[len(b) - rank + i] if i >= rank - len(b) else 1
        if da == db:
            result.append(da)
        elif da == 1:
            result.append(db)
        elif db == 1:
            result.append(da)
        else:
            raise ShapeError(f"cannot broadcast shapes {tuple(a)} and {tuple(b)}")
    return tuple(result)


def broadcast_strides(
    shape: Sequence[int], strides: Sequence[int], target_shape: Sequence[int]
) -> Strides:
    shape = normalize_shape(shape)
    strides = tuple(int(s) for s in strides)
    target_shape = normalize_shape(target_shape)
    if len(shape) != len(strides):
        raise ShapeError("shape and strides must have the same length")
    if len(target_shape) < len(shape):
        raise ShapeError(
            f"target shape {target_shape} has fewer dims than source {shape}"
        )
    pad = len(target_shape) - len(shape)
    result: list[int] = []
    for i, target in enumerate(target_shape):
        j = i - pad
        if j < 0:
            result.append(0)
        elif shape[j] == target:
            result.append(strides[j])
        elif shape[j] == 1:
            result.append(0)
        else:
            raise ShapeError(
                f"cannot broadcast shape {shape} with strides {strides} "
                f"to {target_shape}"
            )
    return tuple(result)


def is_contiguous(shape: Sequence[int], strides: Sequence[int]) -> bool:
    shape = normalize_shape(shape)
    strides = tuple(int(s) for s in strides)
    if len(shape) != len(strides):
        raise ShapeError("shape and strides must have the same length")
    if prod(shape) == 0:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True


def index_to_position(index: Sequence[int], strides: Sequence[int]) -> int:
    if len(index) != len(strides):
        raise ShapeError("index and strides must have the same length")
    return int(sum(int(i) * int(s) for i, s in zip(index, strides)))
