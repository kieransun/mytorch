"""guards / cache：判断一份编译产物是否还能复用。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from ..core.device import Device
from ..tensor import Tensor


@dataclass(frozen=True)
class GuardKey:
    device: tuple[str, int]
    model_id: int
    loss_id: int
    structure: tuple
    module_training: tuple[tuple[int, bool], ...]
    params: tuple[tuple[str, int, int, tuple[int, ...], tuple[int, ...], bool], ...]
    inputs: tuple
    has_weights: bool
    requires_grad: tuple[bool, ...]
    alias_pairs: tuple[tuple[int, int, bool], ...]
    static_attrs: tuple[tuple[str, Any], ...]


def _model_device(model) -> Device:
    for p in model.parameters():
        return p.device
    return Device.cpu()


def _static_attrs(model) -> tuple[tuple[str, Any], ...]:
    attrs: list[tuple[str, Any]] = []
    for i, module in enumerate(model.modules()):
        for name in ("eps", "p", "causal", "scale"):
            value = getattr(module, name, None)
            if isinstance(value, (bool, int, float, str)):
                attrs.append((f"{i}.{name}", value))
    for name in ("max_len", "vocab_size", "d_model", "n_heads"):
        value = getattr(model, name, None)
        if isinstance(value, (bool, int, float, str)):
            attrs.append((f"model.{name}", value))
    return tuple(attrs)


def _storage_identity(t: Tensor) -> int:
    return id(t._impl.storage)


def build_guard_key(model, loss_fn, batch) -> GuardKey:
    device = _model_device(model)
    tensors = tuple(batch)
    params = tuple(
        (
            name,
            id(p),
            int(p._impl.storage.data_ptr()),
            tuple(int(s) for s in p.shape),
            tuple(int(s) for s in p._impl.strides),
            bool(p.requires_grad),
        )
        for name, p in model.named_parameters()
    )
    inputs = tuple(
        None
        if t is None
        else (
            tuple(int(s) for s in t.shape),
            tuple(int(s) for s in t._impl.strides),
            str(t.dtype),
            str(t.device),
        )
        for t in tensors
    )
    alias_pairs = tuple(
        (i, j, _storage_identity(tensors[i]) == _storage_identity(tensors[j]))
        for i in range(len(tensors))
        for j in range(i + 1, len(tensors))
        if tensors[i] is not None and tensors[j] is not None
    )
    return GuardKey(
        device=(device.kind, device.index),
        model_id=id(model),
        loss_id=id(loss_fn),
        structure=(
            type(model).__name__,
            tuple(type(m).__name__ for m in model.modules()),
            tuple(
                (name, tuple(int(s) for s in p.shape))
                for name, p in model.named_parameters()
            ),
        ),
        module_training=tuple(
            (i, bool(m.training)) for i, m in enumerate(model.modules())
        ),
        params=params,
        inputs=inputs,
        has_weights=len(tensors) > 2 and tensors[2] is not None,
        requires_grad=tuple(
            bool(t.requires_grad) if t is not None else False for t in tensors
        ),
        alias_pairs=alias_pairs,
        static_attrs=_static_attrs(model),
    )


class GuardCache:
    """LRU cache；淘汰时关闭旧的 executable，避免显存泄漏。"""

    def __init__(self, limit: int = 8):
        self.limit = max(1, int(limit))
        self._items: OrderedDict[GuardKey, Any] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: GuardKey):
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return item

    def put(self, key: GuardKey, item) -> None:
        if key in self._items:
            self._items[key] = item
            self._items.move_to_end(key)
            return
        self._items[key] = item
        while len(self._items) > self.limit:
            _, old = self._items.popitem(last=False)
            self.evictions += 1
            close = getattr(old, "close", None)
            if close is not None:
                close()

    def clear(self) -> None:
        for item in self._items.values():
            close = getattr(item, "close", None)
            if close is not None:
                close()
        self._items.clear()

    def stats(self) -> dict:
        return {
            "cache_size": len(self._items),
            "cache_limit": self.limit,
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "cache_evictions": self.evictions,
        }


__all__ = ["GuardKey", "GuardCache", "build_guard_key"]
