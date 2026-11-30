"""autograd 辅助函数。"""

from __future__ import annotations

from typing import Tuple


def unbroadcast(grad, shape: Tuple[int, ...]):
    """把广播后的梯度归约回目标形状。"""
    if grad.shape == shape:
        return grad

    result = grad
    while result.ndim > len(shape):
        result = result.sum(0)

    for i, (grad_size, target_size) in enumerate(zip(result.shape, shape)):
        if target_size == 1 and grad_size != 1:
            result = result.sum(i, keepdim=True)

    if result.shape != shape:
        result = result.contiguous().view(shape)
    return result


__all__ = ["unbroadcast"]
