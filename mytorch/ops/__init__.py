"""算子层：OpId、Backend 协议与 device 分发。"""

from .dispatch import Backend, get_backend, register_backend
from .op_id import OpId

__all__ = ["OpId", "Backend", "get_backend", "register_backend"]
