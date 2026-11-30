"""核心抽象：设备、数据类型、形状与错误。"""

from .device import Device
from .dtype import DType, FLOAT32
from .error import DeviceError, MyTorchError, OutOfMemoryError, ShapeError
from .shape import (
    broadcast_shape,
    broadcast_strides,
    index_to_position,
    is_contiguous,
    normalize_shape,
    numel,
    prod,
    strides_from_shape,
)

__all__ = [
    "Device",
    "DType",
    "FLOAT32",
    "MyTorchError",
    "ShapeError",
    "DeviceError",
    "OutOfMemoryError",
    "normalize_shape",
    "prod",
    "numel",
    "strides_from_shape",
    "broadcast_shape",
    "broadcast_strides",
    "is_contiguous",
    "index_to_position",
]
