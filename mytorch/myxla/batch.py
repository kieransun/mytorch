"""固定 B/T 输入契约：最后一个 batch 在 host 阶段补齐。"""

from __future__ import annotations

import numpy as np


def pad_examples(examples: np.ndarray, target_batch_size: int, pad_id: int = 0) -> np.ndarray:
    """把 preencode 的 (N, 2, L) int32 数组补到固定 N。

    ids 行用 pad_id；target mask 行保持 0，因此 collate 后的 weights 为 0。
    """
    target = int(target_batch_size)
    if target <= 0:
        raise ValueError(f"target_batch_size must be positive, got {target}")
    if examples.ndim != 3 or examples.shape[1] != 2:
        raise ValueError(f"expected preencode shape (N, 2, L), got {examples.shape}")
    n = int(examples.shape[0])
    if n >= target:
        return examples
    pad = target - n
    pad_rows = np.zeros((pad, examples.shape[1], examples.shape[2]), dtype=np.int32)
    pad_rows[:, 0, :] = int(pad_id)
    return np.concatenate([examples, pad_rows], axis=0)


def pad_batch(batch, target_batch_size: int, pad_id: int = 0):
    """把已经 collate 的 (inputs, labels, weights) host 数组补到固定 B。"""
    inputs, labels, weights = batch
    inputs = np.asarray(inputs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    target = int(target_batch_size)
    if target <= 0:
        raise ValueError(f"target_batch_size must be positive, got {target}")
    b, t = inputs.shape
    if b >= target:
        return inputs, labels, weights
    pad = target - b
    inputs = np.concatenate(
        [inputs, np.full((pad, t), float(pad_id), dtype=np.float32)], axis=0
    )
    labels = np.concatenate(
        [labels, np.full((pad * t,), float(pad_id), dtype=np.float32)],
        axis=0,
    )
    weights = np.concatenate(
        [weights, np.zeros((pad * t,), dtype=np.float32)],
        axis=0,
    )
    return inputs, labels, weights


__all__ = ["pad_examples", "pad_batch"]
