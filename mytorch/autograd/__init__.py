"""自动微分层。"""

from .engine import backward
from .optim import SGD, Adam, Optimizer
from .function import Context, Function, FunctionNode

from ..tensor import (
    Tensor,
    empty,
    enable_grad,
    from_numpy,
    full,
    no_grad,
    randn,
    set_backward_impl,
    tensor,
    zeros,
)
from ..tensor.op_registry import set_op_loader


def _load_functions() -> None:
    """首次调用图算子时加载 functions.py；注册动作发生在模块底部。"""
    from . import functions  # noqa: F401


set_op_loader(_load_functions)
set_backward_impl(backward)

__all__ = [
    "Tensor",
    "Function",
    "Context",
    "FunctionNode",
    "backward",
    "no_grad",
    "enable_grad",
    "empty",
    "zeros",
    "full",
    "from_numpy",
    "tensor",
    "randn",
    "Optimizer",
    "SGD",
    "Adam",
]
