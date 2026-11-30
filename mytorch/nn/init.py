"""参数初始化（host 侧生成一次，随后常驻 device）。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

_rng = np.random.RandomState(0)


def seed(value: int) -> None:
    """固定初始化随机源（CPU/CUDA 用同一份 host 数据）。"""
    global _rng
    _rng = np.random.RandomState(value)


def normal(shape: Sequence[int], std: float = 0.02) -> np.ndarray:
    return (_rng.randn(*shape) * std).astype(np.float32)


def uniform(shape: Sequence[int], low: float = -0.02, high: float = 0.02) -> np.ndarray:
    return _rng.uniform(low, high, size=shape).astype(np.float32)


def zeros(shape: Sequence[int]) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


def xavier_uniform(shape: Sequence[int]) -> np.ndarray:
    if len(shape) != 2:
        raise ValueError("xavier_uniform expects a 2D shape")
    limit = float(np.sqrt(6.0 / (shape[0] + shape[1])))
    return uniform(shape, -limit, limit)


__all__ = ["seed", "normal", "uniform", "zeros", "xavier_uniform"]
