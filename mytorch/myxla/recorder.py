"""Recorder：把真实 backend launch、storage 分配与 fill 记成 primitive IR。"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from typing import Any

from ..core.device import Device
from ..ops import dispatch as dispatch_mod
from ..ops.dispatch import get_backend
from ..ops.op_id import OpId
from ..storage.storage import Storage
from ..tensor.impl import TensorImpl
from . import hooks
from .ir import (
    BOUNDARY,
    CONSTANT,
    INTERNAL_ZERO_INIT,
    PARTIAL_WRITE,
    RNG,
    ZERO_INIT,
    BufferMeta,
    DynamicScalar,
    Graph,
    Prim,
    ValueRef,
    covers_whole_buffer,
)
from .signatures import PRIM_SIGNATURES, PrimSig


class TraceError(RuntimeError):
    """捕获/IR 不完整时抛出；不允许静默继续。"""


class UnsupportedPrimError(TraceError):
    """backend 方法没有签名或没有 lowering。"""


class RecordingBackend:
    """包住真实 backend：记录后原样执行，不改变 eager 语义。"""

    def __init__(self, real, recorder: "Recorder"):
        self._real = real
        self._recorder = recorder

    def __getattr__(self, name: str):
        attr = getattr(self._real, name)
        if name.startswith("_") or not callable(attr):
            return attr
        sig = PRIM_SIGNATURES.get(name)
        if sig is None:
            raise UnsupportedPrimError(
                f"backend method {name!r} has no primitive signature"
            )

        def wrapper(*args, **kwargs):
            return self._recorder.call(name, sig, attr, args, kwargs)

        return wrapper


class Recorder:
    """一次 capture 的状态机。单线程、单 stream。"""

    def __init__(self, device: Device):
        self.device = device
        self.buffers: dict[int, BufferMeta] = {}
        self.prims: list[Prim] = []
        self.dynamic_scalars: dict[str, DynamicScalar] = {}

        self._storage_to_buffer: dict[int, int] = {}
        self._ptr_to_buffer: dict[int, int] = {}
        self._storages: dict[int, Storage] = {}
        self.external_impls: dict[int, TensorImpl] = {}

        self._seed_to_dynamic: dict[int, DynamicScalar] = {}
        self._sigs: dict[str, inspect.Signature] = {}
        self._next_buffer_id = 0
        self._next_prim_id = 0
        self.backward_start: int | None = None
        self.real_calls = 0
        self.recorded_calls = 0
        self._capturing = False

    # ------------------------------------------------------------------
    # capture 生命周期
    # ------------------------------------------------------------------
    @contextmanager
    def capture(self):
        if self._capturing:
            raise TraceError("nested capture is not supported")
        real = get_backend(self.device)
        dispatch_mod._BACKENDS[self.device.kind] = RecordingBackend(real, self)
        try:
            with hooks.install_listeners(self):
                self._capturing = True
                try:
                    yield self
                finally:
                    self._capturing = False
        finally:
            dispatch_mod._BACKENDS[self.device.kind] = real

    def mark_backward_start(self) -> None:
        self.backward_start = len(self.prims)

    def finish(self) -> Graph:
        if self.real_calls != self.recorded_calls:
            raise TraceError(
                f"backend call count mismatch: real={self.real_calls} "
                f"recorded={self.recorded_calls}"
            )
        boundaries = [p for p in self.prims if BOUNDARY in p.effects]
        if boundaries:
            events = ", ".join(str(p.attrs.get("event")) for p in boundaries)
            raise TraceError(
                f"boundary primitives found during capture ({events}); "
                "move H2D/D2H/item outside the compiled step"
            )
        writers = {bid for p in self.prims for bid in p.writes}
        readers = {bid for p in self.prims for bid in p.reads}
        for bid in sorted(readers - writers):
            meta = self.buffers[bid]
            if meta.kind == "workspace":
                raise TraceError(
                    f"buffer b{bid} is read but never written; "
                    "was it created by from_numpy inside the traced step?"
                )
        if self.backward_start is None:
            self.backward_start = len(self.prims)
        graph = Graph(
            buffers=dict(self.buffers),
            prims=list(self.prims),
            device=str(self.device),
            dynamic_scalars=dict(self.dynamic_scalars),
            external_impls=dict(self.external_impls),
            backward_start=self.backward_start,
            real_calls=self.real_calls,
            recorded_calls=self.recorded_calls,
        )
        graph.compute_saved()
        return graph

    def release(self) -> None:
        """释放 trace 期 storage 强引用；Graph 只保留 metadata。"""
        self._storages.clear()
        self._storage_to_buffer.clear()
        self._ptr_to_buffer.clear()
        self.external_impls.clear()
        self.buffers.clear()
        self.prims.clear()
        self.dynamic_scalars.clear()
        self._seed_to_dynamic.clear()

    # ------------------------------------------------------------------
    # storage / fill / boundary
    # ------------------------------------------------------------------
    def on_alloc(self, storage: Storage) -> None:
        if id(storage) in self._storage_to_buffer:
            return
        self._register_storage(storage, "workspace")

    def on_cpu_fill(self, storage: Storage, value: float, numel: int) -> None:
        bid = self._storage_to_buffer.get(id(storage))
        if bid is None:
            bid = self._register_storage(storage, "workspace")
        self._add_fill(bid, value, numel)

    def on_runtime(self, event: str, *args) -> None:
        if event == "fill":
            ptr, value, numel = args
            bid = self._ptr_to_buffer.get(int(ptr))
            if bid is None:
                raise TraceError(f"fill on unknown device pointer 0x{int(ptr):x}")
            self._add_fill(bid, float(value), int(numel))
            return
        if event in ("htod", "dtoh", "upload"):
            self.prims.append(
                Prim(
                    id=self._next_prim_id,
                    kind="boundary",
                    attrs={"event": event},
                    effects=frozenset({BOUNDARY}),
                )
            )
            self._next_prim_id += 1
            return
        raise TraceError(f"unknown runtime event {event!r}")

    def _register_storage(self, storage: Storage, kind: str) -> int:
        bid = self._next_buffer_id
        self._next_buffer_id += 1
        meta = BufferMeta(
            id=bid,
            nbytes=int(storage.nbytes),
            kind=kind,  # type: ignore[arg-type]
            device=str(storage.device),
            dtype=str(storage.dtype),
            trace_storage=storage,
        )
        self.buffers[bid] = meta
        self._storages[id(storage)] = storage
        self._storage_to_buffer[id(storage)] = bid
        self._ptr_to_buffer[int(storage.data_ptr())] = bid
        return bid

    def _add_fill(self, bid: int, value: float, numel: int) -> None:
        meta = self.buffers[bid]
        vr = ValueRef(
            buffer=bid,
            offset=0,
            shape=(int(numel),),
            strides=(1,),
            dtype=meta.dtype,
            device=meta.device,
        )
        effects = {ZERO_INIT} if float(value) == 0.0 else {CONSTANT}
        if int(numel) * 4 < int(meta.nbytes):
            effects.add(PARTIAL_WRITE)
        self.prims.append(
            Prim(
                id=self._next_prim_id,
                kind="fill",
                outputs=(vr,),
                attrs={"value": float(value)},
                writes=frozenset({bid}),
                effects=frozenset(effects),
                arg_values={"out": vr},
            )
        )
        self._next_prim_id += 1

    # ------------------------------------------------------------------
    # primitive 记录
    # ------------------------------------------------------------------
    def call(
        self,
        name: str,
        sig: PrimSig,
        real_fn,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        bound = self._bind(name, real_fn, args, kwargs)
        values = dict(bound.arguments)

        arg_values: dict[str, ValueRef] = {}
        outputs: list[ValueRef] = []
        inputs: list[ValueRef] = []
        inouts: list[ValueRef] = []

        for role, target in (
            (sig.outputs, outputs),
            (sig.inputs, inputs),
            (sig.inouts, inouts),
        ):
            for param in role:
                value = values.get(param)
                if value is None:
                    if param in sig.optional:
                        continue
                    raise TraceError(f"{name}.{param} is None but not optional")
                if not isinstance(value, TensorImpl):
                    raise TraceError(
                        f"{name}.{param} expected TensorImpl, got {type(value)!r}"
                    )
                vr = self._value_ref(value)
                target.append(vr)
                arg_values[param] = vr

        reads = {vr.buffer for vr in inputs} | {vr.buffer for vr in inouts}
        writes = {vr.buffer for vr in outputs} | {vr.buffer for vr in inouts}
        effects = set(sig.effects)

        for vr in outputs + inouts:
            if not covers_whole_buffer(vr, self.buffers[vr.buffer]):
                effects.add(PARTIAL_WRITE)
        if name == "reduce" and int(values["out"].numel) == 1:
            effects.add(INTERNAL_ZERO_INIT)

        attrs: dict[str, Any] = {}
        for param in sig.attrs:
            attrs[param] = self._attr_value(values.get(param))

        dynamic: dict[str, DynamicScalar] = {}
        if name in ("dropout_fw", "dropout_bw"):
            seed = int(values["seed"])
            dynamic["seed"] = self._dynamic_for_seed(name, seed)
            effects.add(RNG)

        prim = Prim(
            id=self._next_prim_id,
            kind=name,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            inouts=tuple(inouts),
            attrs=attrs,
            dynamic=dynamic,
            reads=frozenset(reads),
            writes=frozenset(writes),
            effects=frozenset(effects),
            arg_values=arg_values,
        )
        self._next_prim_id += 1
        self.real_calls += 1
        result = real_fn(*args, **kwargs)
        self.recorded_calls += 1
        self.prims.append(prim)
        return result

    def _bind(self, name: str, real_fn, args: tuple, kwargs: dict):
        signature = self._sigs.get(name)
        if signature is None:
            signature = inspect.signature(real_fn)
            self._sigs[name] = signature
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return bound

    def _value_ref(self, impl: TensorImpl) -> ValueRef:
        storage = impl.storage
        bid = self._storage_to_buffer.get(id(storage))
        if bid is None:
            bid = self._register_storage(storage, "buffer")
            self.external_impls[bid] = impl
        elif self.buffers[bid].kind != "workspace":
            self.external_impls.setdefault(bid, impl)
        return ValueRef(
            buffer=bid,
            offset=int(impl.offset),
            shape=tuple(int(s) for s in impl.shape),
            strides=tuple(int(s) for s in impl.strides),
            dtype=str(impl.dtype),
            device=str(impl.device),
        )

    def value_ref(self, value) -> ValueRef:
        """Trace 期把 Tensor/TensorImpl 转成 ValueRef（供 mark_* 使用）。"""
        impl = getattr(value, "_impl", value)
        if not isinstance(impl, TensorImpl):
            raise TypeError(f"expected Tensor or TensorImpl, got {type(value)!r}")
        return self._value_ref(impl)

    def _dynamic_for_seed(self, kind: str, seed: int) -> DynamicScalar:
        if kind == "dropout_fw":
            if seed in self._seed_to_dynamic:
                raise TraceError(
                    f"duplicate dropout seed {seed}; 31-bit collision or reused seed"
                )
            name = f"dropout_seed:{len(self.dynamic_scalars)}"
            dyn = DynamicScalar(name=name, dtype="int32", value=int(seed))
            self.dynamic_scalars[name] = dyn
            self._seed_to_dynamic[seed] = dyn
            return dyn
        dyn = self._seed_to_dynamic.get(seed)
        if dyn is None:
            raise TraceError(f"dropout_bw has no matching dropout_fw seed {seed}")
        return dyn

    @staticmethod
    def _attr_value(value):
        if value is None:
            return None
        if isinstance(value, OpId):
            return int(value)
        if isinstance(value, (bool, int, float, str)):
            return value
        return str(value)


__all__ = ["Recorder", "RecordingBackend", "TraceError", "UnsupportedPrimError"]
