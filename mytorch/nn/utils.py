"""训练 / 推理边界工具。"""

from __future__ import annotations

from typing import Iterable, List

from ..tensor import Tensor


def clip_grad_norm_(params: Iterable, max_norm: float, eps: float = 1e-6) -> float:
    """在 device 上求平方和，只 D2H 一个标量。"""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0

    total = None
    for g in grads:
        sq = (g * g).sum()
        total = sq if total is None else total + sq

    norm = float(total.item()) ** 0.5
    coef = max_norm / (norm + eps)
    if coef < 1.0:
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * coef
    return norm


def greedy_generate(model, ids: Tensor, max_new_tokens: int, eos_id: int | None = None) -> List[int]:
    """逐 token 贪心解码：每步只在 device 上 argmax，D2H 一个 int。"""
    from ..tensor import no_grad

    limit = getattr(model, "max_len", None)
    produced: List[int] = []
    with no_grad():
        for _ in range(max_new_tokens):
            if limit is not None and ids.shape[-1] >= limit:
                break
            logits = model(ids)
            next_id = int(logits[:, -1, :].argmax().item())
            # EOS 不进入输出（否则 WordLevel 会把它解码成字面量 <eos_en>）
            if eos_id is not None and next_id == eos_id:
                break
            produced.append(next_id)
            ids = _append_id(ids, next_id)
    return produced


def _append_id(ids: Tensor, value: int) -> Tensor:
    """把新 token 追加到序列末尾（边界处重建，KV cache 留给后续版本）。"""
    import numpy as np

    from ..tensor import from_numpy

    host = ids.to_numpy()
    new = np.concatenate(
        [host, np.full(host.shape[:-1] + (1,), float(value), dtype=np.float32)], axis=-1
    )
    return from_numpy(new, device=ids.device)


__all__ = ["clip_grad_norm_", "greedy_generate"]