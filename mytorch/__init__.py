"""MyTorch：高性能、边界清晰的教学用自动微分框架。

分层：core（Device/DType/Shape）→ storage（HostStorage/CudaStorage）→
tensor（TensorImpl + Tensor + factory + grad_mode）→ ops（numpy / CUDA
backend）→ autograd。
"""

from .autograd.engine import backward
from .autograd.function import Context, Function, FunctionNode
from .core.device import Device
from .core.dtype import FLOAT32, DType
from .core.error import DeviceError, MyTorchError, OutOfMemoryError, ShapeError
from .core.shape import (
    broadcast_shape,
    broadcast_strides,
    index_to_position,
    is_contiguous,
    numel,
    prod,
    strides_from_shape,
)
from .storage.allocation import Allocation
from .storage.allocator import HOST_ALLOCATOR, Allocator, HostAllocator
from .storage.cuda import CudaStorage
from .storage.storage import HostStorage, Storage
from .tensor import (
    Tensor,
    empty,
    enable_grad,
    from_numpy,
    full,
    no_grad,
    randn,
    tensor,
    zeros,
)
from .tensor.impl import TensorImpl

# 注册 argmax / compare / broadcast_to / D2H 等不建图的 backend 算子
from .ops import tensor_ops as _tensor_ops  # noqa: F401,E402

__all__ = [
    # core
    "Device",
    "DType",
    "FLOAT32",
    "MyTorchError",
    "ShapeError",
    "DeviceError",
    "OutOfMemoryError",
    "prod",
    "numel",
    "strides_from_shape",
    "broadcast_shape",
    "broadcast_strides",
    "is_contiguous",
    "index_to_position",
    # storage
    "Allocation",
    "Allocator",
    "HostAllocator",
    "HOST_ALLOCATOR",
    "Storage",
    "HostStorage",
    "CudaStorage",
    # tensor
    "TensorImpl",
    "Tensor",
    # autograd
    "Function",
    "Context",
    "FunctionNode",
    "backward",
    "no_grad",
    "enable_grad",
    # factories
    "empty",
    "zeros",
    "full",
    "from_numpy",
    "tensor",
    "randn",
]
