"""张量层：TensorImpl、Tensor API、工厂与 grad mode。

目录内部分工：
- impl.py / views.py / impl_factory.py：ops 之下的纯值层
- tensor.py / factory.py / grad_mode.py / op_registry.py：用户可见的 Tensor API

Tensor 不 import ops / autograd；图算子由 autograd 注册，raw 算子由 ops 注册。
"""

from .impl import TensorImpl
from .impl_factory import (
    empty_impl,
    from_numpy_impl,
    full_impl,
    randn_impl,
    zeros_impl,
)
from .views import permute, slice, view
from .grad_mode import enable_grad, is_enabled, no_grad
from .tensor import Tensor, set_backward_impl
from .factory import empty, from_numpy, full, randn, tensor, zeros
from .op_registry import (
    apply_op,
    apply_raw_op,
    register_op,
    register_raw_op,
    registered_ops,
    registered_raw_ops,
    set_op_loader,
)

__all__ = [
    "Tensor",
    "TensorImpl",
    "view",
    "permute",
    "slice",
    "empty_impl",
    "zeros_impl",
    "full_impl",
    "from_numpy_impl",
    "randn_impl",
    "empty",
    "zeros",
    "full",
    "from_numpy",
    "tensor",
    "randn",
    "no_grad",
    "enable_grad",
    "is_enabled",
    "set_backward_impl",
    "apply_op",
    "apply_raw_op",
    "register_op",
    "register_raw_op",
    "registered_ops",
    "registered_raw_ops",
    "set_op_loader",
]
