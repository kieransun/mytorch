"""autograd 反向引擎。"""

from __future__ import annotations

from typing import Optional

from ..tensor.tensor import Tensor


def _topological_order(root: Tensor) -> list[Tensor]:
    """显式栈的后序遍历，避免深图触发 RecursionError。"""
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(root, False)]

    while stack:
        node, expanded = stack.pop()
        key = id(node)
        if expanded:
            order.append(node)
            continue
        if key in visited:
            continue
        visited.add(key)
        stack.append((node, True))
        grad_fn = node.grad_fn
        if grad_fn is not None:
            for inp in grad_fn.inputs:
                if id(inp) not in visited:
                    stack.append((inp, False))
    return order


def backward(
    root: Tensor,
    grad: Optional[Tensor] = None,
    *,
    retain_graph: bool = False,
) -> None:
    """从 root 开始反向传播。只给叶子张量写 .grad。"""
    from ..tensor import full, no_grad
    from .utils import unbroadcast

    if grad is None:
        if root.numel != 1:
            raise RuntimeError(
                f"grad must be provided for non-scalar tensor with shape {root.shape}"
            )
        grad = full(root.shape, 1.0, device=root.device)
    if not isinstance(grad, Tensor):
        raise TypeError(f"grad must be a Tensor, got {type(grad)!r}")

    if root.grad_fn is None:
        if not root.requires_grad:
            raise RuntimeError("backward called on a tensor that does not require grad")
        if not root.is_leaf:
            raise RuntimeError(
                "backward through the graph a second time; the graph has already "
                "been freed (pass retain_graph=True to keep it)"
            )

    if grad.shape != root.shape:
        raise RuntimeError(
            f"backward grad shape {grad.shape} does not match tensor shape {root.shape}"
        )

    with no_grad():
        order = _topological_order(root)
        grads: dict[int, Tensor] = {id(root): grad}

        for t in reversed(order):
            g = grads.pop(id(t), None)
            if g is None:
                continue

            if t.grad_fn is None:
                if t.requires_grad:
                    t.grad = g if t.grad is None else t.grad + g
                continue

            input_grads = t.grad_fn.fn.backward(t.grad_fn.ctx, g)
            if not isinstance(input_grads, tuple):
                input_grads = (input_grads,)

            for inp, inp_grad in zip(t.grad_fn.inputs, input_grads):
                if inp_grad is None or not inp.requires_grad:
                    continue
                inp_grad = unbroadcast(inp_grad, inp.shape)
                key = id(inp)
                if key in grads:
                    grads[key] = grads[key] + inp_grad
                else:
                    grads[key] = inp_grad

            if not retain_graph:
                t.grad_fn.ctx.saved_tensors = ()
                t.grad_fn.inputs = ()
                t.grad_fn = None


__all__ = ["backward"]
