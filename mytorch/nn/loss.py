"""fused cross-entropy：logsumexp + gather，不建 one-hot。

支持按行权重（用于只对 target 侧计算 loss 的 prefix-LM）：
    loss = sum_i w_i * CE_i / sum_i w_i
"""

from __future__ import annotations

from ..tensor import Tensor, empty
from ..autograd.function import Function
from ..ops.dispatch import get_backend
from .module import Module


class CrossEntropyFn(Function):
    @staticmethod
    def forward(ctx, logits: Tensor, targets: Tensor, weights=None) -> Tensor:
        logits = logits.contiguous()
        targets = targets.contiguous()
        rows, cols = logits.shape
        backend = get_backend(logits.device)
        loss = empty((), device=logits.device)

        if weights is None:
            backend.cross_entropy_fw(
                loss._impl, logits._impl, targets._impl, rows, cols, 1.0 / rows
            )
            ctx.save_for_backward(logits, targets, rows, cols, None, None)
        else:
            weights = weights.contiguous()
            # 归一化常数留在 device 上，避免每步 D2H
            denom = weights.sum()
            backend.cross_entropy_fw(
                loss._impl,
                logits._impl,
                targets._impl,
                rows,
                cols,
                1.0,
                weights._impl,
                denom._impl,
            )
            ctx.save_for_backward(logits, targets, rows, cols, weights, denom)
        return loss

    @staticmethod
    def backward(ctx, grad: Tensor):
        logits, targets, rows, cols, weights, denom = ctx.saved_tensors
        dx = empty(logits.shape, device=logits.device)
        get_backend(logits.device).cross_entropy_bw(
            dx._impl,
            logits._impl,
            targets._impl,
            rows,
            cols,
            1.0 / rows if weights is None else 1.0,
            None if weights is None else weights._impl,
            None if denom is None else denom._impl,
        )
        # 上游梯度通常是 1.0；用乘 0-d 的方式避免 D2H
        return (dx * grad, None, None)


class CrossEntropy(Module):
    """logits: (N, V)，targets: (N,) 的整数 id（float32）。

    weights 为 (N,) 的 0/1 掩码时，只有权重为 1 的位置参与 loss（prefix-LM 的 target-only）。
    """

    def forward(self, logits: Tensor, targets: Tensor, weights=None) -> Tensor:
        if logits.ndim != 2:
            raise ValueError(f"cross_entropy expects 2D logits, got {logits.shape}")
        if targets.numel != logits.shape[0]:
            raise ValueError(
                f"targets numel {targets.numel} != rows {logits.shape[0]}"
            )
        if weights is not None and weights.numel != logits.shape[0]:
            raise ValueError(
                f"weights numel {weights.numel} != rows {logits.shape[0]}"
            )
        return CrossEntropyFn.apply(logits, targets, weights)


__all__ = ["CrossEntropy", "CrossEntropyFn"]
