"""Function / Context / FunctionNode。"""

from __future__ import annotations

from typing import Any, Tuple


class Context:
    """保存 forward 到 backward 之间需要的信息。"""

    def __init__(self, no_grad: bool = False):
        self.no_grad = no_grad
        self.saved_tensors: Tuple[Any, ...] = ()
        # 与 apply 的位置参数一一对应：只有需要梯度的输入才值得计算
        self.needs_input_grad: Tuple[bool, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        if not self.no_grad:
            self.saved_tensors = values


class FunctionNode:
    """计算图节点。"""

    __slots__ = ("fn", "ctx", "inputs")

    def __init__(self, fn, ctx: Context, inputs: Tuple[Any, ...]):
        self.fn = fn
        self.ctx = ctx
        self.inputs = inputs


class Function:
    """所有 autograd 算子的基类。"""

    @classmethod
    def apply(cls, *args):
        from ..tensor.grad_mode import is_enabled
        from ..tensor.tensor import Tensor

        input_tensors = tuple(t for t in args if isinstance(t, Tensor))
        requires_grad = is_enabled() and any(
            t.requires_grad for t in input_tensors
        )
        ctx = Context(no_grad=not requires_grad)
        ctx.needs_input_grad = tuple(
            isinstance(t, Tensor) and t.requires_grad for t in args
        )
        out = cls.forward(ctx, *args)

        if requires_grad:
            out.requires_grad = True
            out.is_leaf = False
            out.grad_fn = FunctionNode(cls, ctx, input_tensors)
        else:
            out.requires_grad = False
            out.is_leaf = True
            out.grad_fn = None
        return out

    @staticmethod
    def forward(ctx: Context, *tensors):
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Context, grad):
        raise NotImplementedError


__all__ = ["Context", "FunctionNode", "Function"]
