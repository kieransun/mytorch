"""视图辅助函数：全部返回零拷贝 TensorImpl。"""

from __future__ import annotations

from typing import Sequence

from .impl import TensorImpl


def view(impl: TensorImpl, shape: Sequence[int]) -> TensorImpl:
    return impl.view(shape)


def permute(impl: TensorImpl, order: Sequence[int]) -> TensorImpl:
    return impl.permute(order)


def slice(impl: TensorImpl, index) -> TensorImpl:
    return impl.slice(index)


__all__ = ["view", "permute", "slice"]
