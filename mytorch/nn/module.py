"""Module / Parameter / ModuleList / Sequential。"""

from __future__ import annotations

from typing import Dict, Iterator, Optional, Tuple

from ..tensor import Tensor
from ..core.device import Device


class Parameter(Tensor):
    """可训练参数：requires_grad 的叶子张量。"""

    __slots__ = ()

    def __init__(self, data: Tensor, requires_grad: bool = True):
        if not isinstance(data, Tensor):
            raise TypeError(f"Parameter expects a Tensor, got {type(data)!r}")
        Tensor.__init__(
            self,
            data._impl,
            requires_grad=requires_grad,
            is_leaf=True,
        )


class Module:
    """显式注册参数与子模块。

    缺失属性走默认 AttributeError（不返回 None）。
    """

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    # ---- 注册 ----
    def __setattr__(self, name: str, value) -> None:
        params = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")
        if params is not None:
            if isinstance(value, Parameter):
                params[name] = value
            elif isinstance(value, Module):
                modules[name] = value
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        object.__delattr__(self, name)

    # ---- 遍历 ----
    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        seen = set()
        for name, p in self._parameters.items():
            if id(p) in seen:
                continue
            seen.add(id(p))
            yield (f"{prefix}{name}" if not prefix else f"{prefix}.{name}", p)
        for name, child in self._modules.items():
            child_prefix = f"{prefix}{name}" if not prefix else f"{prefix}.{name}"
            for item in child.named_parameters(child_prefix):
                if id(item[1]) in seen:
                    continue
                seen.add(id(item[1]))
                yield item

    def parameters(self) -> Iterator[Parameter]:
        for _, p in self.named_parameters():
            yield p

    def modules(self) -> Iterator["Module"]:
        yield self
        for child in self._modules.values():
            yield from child.modules()

    # ---- 模式 ----
    def train(self, mode: bool = True) -> "Module":
        object.__setattr__(self, "training", bool(mode))
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    # ---- device ----
    def to(self, device) -> "Module":
        from ..tensor import no_grad

        if isinstance(device, str):
            device = Device(device.partition(":")[0], int(device.partition(":")[2] or 0))
        for name, p in self._parameters.items():
            if p.device == device:
                continue
            with no_grad():
                moved = p.to(device)
            self._parameters[name] = Parameter(moved)
            object.__setattr__(self, name, self._parameters[name])
        for child in self._modules.values():
            child.to(device)
        return self

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad_()

    # ---- 权重存取 ----
    def state_dict(self) -> Dict[str, Tensor]:
        return {name: p for name, p in self.named_parameters()}

    def load_state_dict(self, state: Dict[str, Tensor], strict: bool = True) -> None:
        """原地拷贝权重（不替换 Parameter 对象，优化器状态不受影响）。"""
        from ..tensor import no_grad
        from ..ops.dispatch import get_backend
        from ..ops.op_id import OpId

        missing = []
        for name, param in self.named_parameters():
            if name not in state:
                missing.append(name)
                continue
            src = state[name]
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(
                    f"shape mismatch for {name}: ckpt {tuple(src.shape)} vs "
                    f"model {tuple(param.shape)}"
                )
            with no_grad():
                if src.device != param.device:
                    src = src.to(param.device)
                get_backend(param.device).map(param._impl, src._impl, OpId.ID)
        if strict and missing:
            raise KeyError(f"missing keys in state_dict: {missing}")

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__}.forward is not implemented")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def __repr__(self) -> str:
        children = ", ".join(f"{n}={type(m).__name__}" for n, m in self._modules.items())
        return f"{type(self).__name__}({children})"


class ModuleList(Module):
    """可变层数容器。"""

    def __init__(self, modules=None) -> None:
        super().__init__()
        if modules:
            for m in modules:
                self.append(m)

    def append(self, module: Module) -> "ModuleList":
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList expects Module, got {type(module)!r}")
        self._modules[str(len(self._modules))] = module
        return self

    def __getitem__(self, index: int) -> Module:
        return self._modules[str(index)]

    def __setitem__(self, index: int, module: Module) -> None:
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList expects Module, got {type(module)!r}")
        self._modules[str(index)] = module

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self):
        for i in range(len(self._modules)):
            yield self._modules[str(i)]

    def forward(self, *args, **kwargs):
        raise NotImplementedError("ModuleList is a container; iterate over it")


class Sequential(Module):
    def __init__(self, *modules) -> None:
        super().__init__()
        for m in modules:
            self.append(m)

    def append(self, module: Module) -> "Sequential":
        if not isinstance(module, Module):
            raise TypeError(f"Sequential expects Module, got {type(module)!r}")
        self._modules[str(len(self._modules))] = module
        return self

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, index: int) -> Module:
        return self._modules[str(index)]

    def __iter__(self):
        for i in range(len(self._modules)):
            yield self._modules[str(i)]

    def forward(self, x):
        for module in self:
            x = module(x)
        return x


__all__ = ["Parameter", "Module", "ModuleList", "Sequential"]
