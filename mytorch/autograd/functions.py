"""基础 autograd 算子实现。"""

from __future__ import annotations

from ..core.error import ShapeError
from ..core.shape import broadcast_shape
from ..ops.dispatch import get_backend
from ..ops.matmul_layout import prepare_matmul_operand
from ..ops.op_id import OpId
from ..tensor.factory import empty
from ..tensor.grad_mode import no_grad
from ..tensor.tensor import Tensor
from .function import Function
from .utils import unbroadcast
from ..tensor.op_registry import register_op


class Add(Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
        out = empty(broadcast_shape(a.shape, b.shape), device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, b._impl, OpId.ADD)
        ctx.save_for_backward(a.shape, b.shape)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        a_shape, b_shape = ctx.saved_tensors
        grad_a = unbroadcast(grad, a_shape) if ctx.needs_input_grad[0] else None
        grad_b = unbroadcast(grad, b_shape) if ctx.needs_input_grad[1] else None
        return grad_a, grad_b


class Mul(Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
        out = empty(broadcast_shape(a.shape, b.shape), device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, b._impl, OpId.MUL)
        ctx.save_for_backward(a, b)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        a, b = ctx.saved_tensors
        grad_a = unbroadcast(grad * b, a.shape) if ctx.needs_input_grad[0] else None
        grad_b = unbroadcast(grad * a, b.shape) if ctx.needs_input_grad[1] else None
        return grad_a, grad_b


class Sub(Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
        out = empty(broadcast_shape(a.shape, b.shape), device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, b._impl, OpId.SUB)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        grad_a = grad if ctx.needs_input_grad[0] else None
        grad_b = Neg.apply(grad) if ctx.needs_input_grad[1] else None
        return grad_a, grad_b


class Div(Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
        out = empty(broadcast_shape(a.shape, b.shape), device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, b._impl, OpId.DIV)
        ctx.save_for_backward(a, b)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        a, b = ctx.saved_tensors
        grad_a = Div.apply(grad, b) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            grad_b = Neg.apply(Div.apply(Mul.apply(grad, a), Mul.apply(b, b)))
        else:
            grad_b = None
        return (grad_a, grad_b)


class Neg(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.NEG)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        return (Neg.apply(grad),)


class ReLU(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.RELU)
        ctx.save_for_backward(a)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (a,) = ctx.saved_tensors
        out = empty(a.shape, device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, grad._impl, OpId.RELU_BACK)
        return (out,)


class Exp(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.EXP)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (out,) = ctx.saved_tensors
        return (out * grad,)


class Log(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.LOG)
        ctx.save_for_backward(a)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (a,) = ctx.saved_tensors
        out = empty(a.shape, device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, grad._impl, OpId.LOG_BACK)
        return (out,)


class Tanh(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.TANH)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (out,) = ctx.saved_tensors
        result = empty(out.shape, device=out.device)
        get_backend(out.device).zip(
            result._impl, out._impl, grad._impl, OpId.TANH_BACK
        )
        return (result,)


class Sigmoid(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.SIGMOID)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (out,) = ctx.saved_tensors
        result = empty(out.shape, device=out.device)
        get_backend(out.device).zip(
            result._impl, out._impl, grad._impl, OpId.SIGMOID_BACK
        )
        return (result,)


class GELU(Function):
    """GPT-2 的 tanh 近似 GELU。"""

    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.GELU)
        ctx.save_for_backward(a)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (a,) = ctx.saved_tensors
        out = empty(a.shape, device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, grad._impl, OpId.GELU_BACK)
        return (out,)


class Inv(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.INV)
        ctx.save_for_backward(a)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (a,) = ctx.saved_tensors
        out = empty(a.shape, device=a.device)
        get_backend(a.device).zip(out._impl, a._impl, grad._impl, OpId.INV_BACK)
        return (out,)


class PowScalar(Function):
    @staticmethod
    def forward(ctx, a: Tensor, scalar: float) -> Tensor:
        a = a.contiguous()
        out = empty(a.shape, device=a.device)
        get_backend(a.device).pow_scalar(out._impl, a._impl, scalar)
        ctx.save_for_backward(a, scalar)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        a, scalar = ctx.saved_tensors
        out = empty(a.shape, device=a.device)
        get_backend(a.device).pow_scalar_back(
            out._impl, a._impl, grad.contiguous()._impl, scalar
        )
        return (out,)


class Sum(Function):
    @staticmethod
    def forward(ctx, a: Tensor, dim: int, keepdim: bool) -> Tensor:
        dim = int(dim)
        keep_shape = list(a.shape)
        keep_shape[dim] = 1
        out = empty(tuple(keep_shape), device=a.device)
        get_backend(a.device).reduce(out._impl, a._impl, dim, OpId.SUM)
        ctx.save_for_backward(a.shape, dim, keepdim)
        if not keepdim:
            new_shape = tuple(s for i, s in enumerate(a.shape) if i != dim)
            out = Tensor._from_impl(out._impl.view(new_shape))
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        a_shape, dim, keepdim = ctx.saved_tensors
        if not keepdim:
            keep_shape = list(a_shape)
            keep_shape[dim] = 1
            grad = grad.contiguous().view(tuple(keep_shape))
        return (grad._broadcast_to(a_shape),)


class MatMul(Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
        if a.ndim == 2 and b.ndim == 2:
            out_shape = (a.shape[0], b.shape[1])
        elif a.ndim == 3 and b.ndim == 3:
            if a.shape[0] != b.shape[0]:
                raise ShapeError(
                    f"batched matmul requires equal batch sizes, "
                    f"got {a.shape[0]} and {b.shape[0]}"
                )
            out_shape = (a.shape[0], a.shape[1], b.shape[2])
        elif a.ndim == 3 and b.ndim == 2:
            out_shape = (a.shape[0], a.shape[1], b.shape[1])
        else:
            raise NotImplementedError(
                f"matmul supports 2D@2D, 3D@3D and 3D@2D, got {a.shape} @ {b.shape}"
            )
        if a.shape[-1] != b.shape[-2]:
            raise ShapeError(
                f"matmul shape mismatch: {a.shape} @ {b.shape}"
            )
        a = prepare_matmul_operand(a)
        b = prepare_matmul_operand(b)
        # 3D@2D Linear can be flattened to one 2D GEMM (batch dim folded
        # into M). Only when a is packed contiguous; otherwise keep 3D.
        flat_3d2d = a.ndim == 3 and b.ndim == 2 and a.is_contiguous()
        if flat_3d2d:
            bsz, m, k = a.shape
            n = b.shape[1]
            a2 = Tensor._from_impl(a._impl.view((bsz * m, k)))
            out2 = empty((bsz * m, n), device=a.device)
            get_backend(a.device).matmul(out2._impl, a2._impl, b._impl)
            out = Tensor._from_impl(out2._impl.view(out_shape))
        else:
            out = empty(out_shape, device=a.device)
            get_backend(a.device).matmul(out._impl, a._impl, b._impl)
        ctx.save_for_backward(a, b)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        a, b = ctx.saved_tensors
        grad_a = grad_b = None
        flat_3d2d = a.ndim == 3 and b.ndim == 2 and a.is_contiguous()
        if flat_3d2d:
            bsz, m, k = a.shape
            n = b.shape[1]
            g = grad if grad.is_contiguous() else grad.contiguous()
            g2 = Tensor._from_impl(g._impl.view((bsz * m, n)))
            if ctx.needs_input_grad[0]:
                ga2 = MatMul.apply(g2, b.permute(1, 0))
                grad_a = Tensor._from_impl(ga2._impl.view((bsz, m, k)))
            if ctx.needs_input_grad[1]:
                a2 = Tensor._from_impl(a._impl.view((bsz * m, k)))
                grad_b = MatMul.apply(a2.permute(1, 0), g2)
            return grad_a, grad_b
        if ctx.needs_input_grad[0]:
            if a.ndim == 2:
                grad_a = MatMul.apply(grad, b.permute(1, 0))
            elif b.ndim == 3:
                grad_a = MatMul.apply(grad, b.permute(0, 2, 1))
            else:
                grad_a = MatMul.apply(grad, b.permute(1, 0))
        if ctx.needs_input_grad[1]:
            if a.ndim == 2:
                grad_b = MatMul.apply(a.permute(1, 0), grad)
            elif b.ndim == 3:
                grad_b = MatMul.apply(a.permute(0, 2, 1), grad)
            else:
                # a: (B, M, K) @ b: (K, N) -> 对 batch 求和
                grad_b = MatMul.apply(a.permute(0, 2, 1), grad).sum(0)
        return grad_a, grad_b


class View(Function):
    @staticmethod
    def forward(ctx, a: Tensor, shape: tuple[int, ...]) -> Tensor:
        out = Tensor._from_impl(a._impl.view(shape))
        ctx.save_for_backward(a.shape)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (shape,) = ctx.saved_tensors
        return (grad.contiguous().view(shape),)


class Permute(Function):
    @staticmethod
    def forward(ctx, a: Tensor, order: tuple[int, ...]) -> Tensor:
        out = Tensor._from_impl(a._impl.permute(order))
        ctx.save_for_backward(order)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        (order,) = ctx.saved_tensors
        inverse = [0] * len(order)
        for i, axis in enumerate(order):
            inverse[axis] = i
        return (grad.permute(tuple(inverse)),)


class Slice(Function):
    """基础索引：前向是零拷贝视图，反向把梯度写回对应区域。

    反向必须按「输入的逻辑布局」重建偏移，而不是复用前向的物理 strides：
    输入可能是 permute 之后的视图，它的 strides 不能套在新建的连续梯度张量上。
    """

    @staticmethod
    def forward(ctx, a: Tensor, index) -> Tensor:
        impl = a._impl.slice(index)
        ctx.save_for_backward(a.shape, index, a.device)
        return Tensor._from_impl(impl)

    @staticmethod
    def backward(ctx, grad: Tensor):
        from ..tensor.impl import TensorImpl
        from ..tensor.factory import zeros

        a_shape, index, device = ctx.saved_tensors
        out = zeros(a_shape, device=device)
        # 用连续布局的 dummy impl 复用同一套 slice 语义，得到逻辑 offset/strides
        dense = TensorImpl(out._impl.storage, a_shape)
        view = dense.slice(index)
        get_backend(device).map(view, grad._impl, OpId.ID)
        return (out,)


class Copy(Function):
    @staticmethod
    def forward(ctx, a: Tensor) -> Tensor:
        out = empty(a.shape, device=a.device)
        get_backend(a.device).map(out._impl, a._impl, OpId.ID)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        return (grad,)


class ToDevice(Function):
    """显式 device 搬运；反向把梯度搬回原 device。"""

    @staticmethod
    def forward(ctx, a: Tensor, device) -> Tensor:
        from ..tensor.impl_factory import from_numpy_impl

        with no_grad():
            data = a.to_numpy()
        impl = from_numpy_impl(data, device=device)
        ctx.save_for_backward(a.device)
        return Tensor._from_impl(impl)

    @staticmethod
    def backward(ctx, grad: Tensor):
        (device,) = ctx.saved_tensors
        return (grad.to(device),)


__all__ = [
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Neg",
    "ReLU",
    "Exp",
    "Log",
    "Tanh",
    "GELU",
    "Sigmoid",
    "Inv",
    "PowScalar",
    "Sum",
    "MatMul",
    "View",
    "Permute",
    "Slice",
    "Copy",
    "ToDevice",
]

# ---------------------------------------------------------------------------
# 注册给 Tensor 的算子表
#
# Tensor 只调 apply_op("add", ...)，不再 import 这些类；名字是本模块与
# tensor 层之间的唯一契约。新增算子时：写 Function 类 + 在这里注册一行。
# ---------------------------------------------------------------------------
_OP_TABLE = {
    "add": Add,
    "sub": Sub,
    "mul": Mul,
    "div": Div,
    "neg": Neg,
    "relu": ReLU,
    "exp": Exp,
    "log": Log,
    "tanh": Tanh,
    "sigmoid": Sigmoid,
    "gelu": GELU,
    "inv": Inv,
    "pow_scalar": PowScalar,
    "sum": Sum,
    "matmul": MatMul,
    "view": View,
    "permute": Permute,
    "slice": Slice,
    "copy": Copy,
    "to_device": ToDevice,
}

for _name, _fn in _OP_TABLE.items():
    register_op(_name, _fn.apply)
del _name, _fn
