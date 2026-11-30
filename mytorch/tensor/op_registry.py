"""算子注册表：Tensor 只按名字请求图算子，autograd 负责注册实现。

这一层属于 tensor 层，**不 import autograd**。autograd 在包初始化时通过
`set_op_loader` 注入一个惰性加载器；第一次调用图算子时才加载
`autograd/functions.py`，所以 `import mytorch` 仍然不会定义 20 个 Function。

为什么要这层间接：
- 如果 Tensor 直接 `from .functions import Add`，会形成
  `Tensor -> functions -> Tensor` 的循环依赖；
- 惰性 import 只能把 ImportError 推迟到调用时，静态依赖仍然存在；
- 注册表把依赖倒过来：Tensor 只知道算子名，autograd 知道 Tensor。
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

_REGISTRY: Dict[str, Callable] = {}
_RAW_REGISTRY: Dict[str, Callable] = {}
_LOADER: Optional[Callable[[], None]] = None
_LOADING = False


def register_op(name: str, fn: Callable) -> None:
    """注册一个图算子。`name` 是 Tensor 方法使用的字符串键。"""
    if not name:
        raise ValueError("op name must be non-empty")
    if not callable(fn):
        raise TypeError(f"op {name!r} must be callable")
    _REGISTRY[name] = fn


def register_raw_op(name: str, fn: Callable) -> None:
    """注册一个不建图的 backend 算子（argmax / compare / broadcast_to / D2H）。"""
    if not name:
        raise ValueError("raw op name must be non-empty")
    if not callable(fn):
        raise TypeError(f"raw op {name!r} must be callable")
    _RAW_REGISTRY[name] = fn


def apply_raw_op(name: str, *args, **kwargs):
    """调用不建图的 backend 算子；必须由 ops 层先注册。"""
    fn = _RAW_REGISTRY.get(name)
    if fn is None:
        raise RuntimeError(
            f"backend op {name!r} is not registered; "
            "import mytorch.ops.tensor_ops first"
        )
    return fn(*args, **kwargs)


def set_op_loader(loader: Optional[Callable[[], None]]) -> None:
    """由 autograd 注入：在首次遇到未注册算子时加载 functions.py。"""
    global _LOADER
    _LOADER = loader


def apply_op(name: str, *args, **kwargs):
    """按名字调用图算子；未注册时先尝试惰性加载一次。"""
    global _LOADING

    fn = _REGISTRY.get(name)
    if fn is None and _LOADER is not None and not _LOADING:
        _LOADING = True
        try:
            _LOADER()
        finally:
            _LOADING = False
        fn = _REGISTRY.get(name)
    if fn is None:
        raise RuntimeError(
            f"autograd op {name!r} is not registered; "
            "import mytorch (which imports mytorch.autograd) first"
        )
    return fn(*args, **kwargs)


def registered_ops() -> Tuple[str, ...]:
    """当前已注册的图算子名（排序后），主要用于测试与诊断。"""
    return tuple(sorted(_REGISTRY))


def registered_raw_ops() -> Tuple[str, ...]:
    """当前已注册的 backend 算子名（排序后）。"""
    return tuple(sorted(_RAW_REGISTRY))


__all__ = [
    "register_op",
    "register_raw_op",
    "set_op_loader",
    "apply_op",
    "apply_raw_op",
    "registered_ops",
    "registered_raw_ops",
]
