"""不建图的 Tensor backend 算子。

Tensor 层不 import ops；这些函数在 ops 层实现并注册到
`tensor.op_registry`，Tensor 只按名字调用：

    argmax / eq / ne / broadcast_to / to_numpy

它们不构造 FunctionNode，也不依赖 autograd。
"""

from __future__ import annotations

import numpy as np

from ..core.shape import broadcast_shape
from ..tensor import Tensor, empty
from ..tensor.op_registry import register_raw_op
from .dispatch import get_backend
from .op_id import OpId


def _argmax(x: Tensor) -> Tensor:
    cols = x.shape[-1]
    rows = x.numel // cols
    src = x if x._impl.is_contiguous() else x.contiguous()
    out = empty(x.shape[:-1], device=x.device)
    get_backend(x.device).argmax(out._impl, src._impl, rows, cols)
    return out


def _compare(x: Tensor, rhs: Tensor, op_id: int) -> Tensor:
    out = empty(broadcast_shape(x.shape, rhs.shape), device=x.device)
    get_backend(x.device).zip(out._impl, x._impl, rhs._impl, op_id)
    return out


def _eq(x: Tensor, rhs: Tensor) -> Tensor:
    return _compare(x, rhs, OpId.EQ)


def _ne(x: Tensor, rhs: Tensor) -> Tensor:
    return _compare(x, rhs, OpId.NE)


def _broadcast_to(x: Tensor, shape) -> Tensor:
    out = empty(shape, device=x.device)
    get_backend(x.device).broadcast_to(out._impl, x._impl)
    return out


def _to_numpy(x: Tensor) -> np.ndarray:
    if x.device.is_cpu:
        return np.array(x._impl.numpy_view(), copy=True)
    source = x if x._impl.is_contiguous() else x.contiguous()
    out = np.empty(source.numel, dtype=np.float32)
    source._impl.storage.copy_to_host(
        out, source._impl.offset * source.dtype.itemsize
    )
    return out.reshape(source.shape)


register_raw_op("argmax", _argmax)
register_raw_op("eq", _eq)
register_raw_op("ne", _ne)
register_raw_op("broadcast_to", _broadcast_to)
register_raw_op("to_numpy", _to_numpy)

__all__ = []
