"""primitive IR：Buffer / ValueRef / Prim / Graph。

这一层只描述“真实执行了什么”，不做优化、不分配显存、不调用 backend。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Literal

from ..core.shape import is_contiguous, prod

BufferId = int

# effects
PURE = "pure"
INPLACE = "inplace"
ATOMIC_ACCUM = "atomic_accum"
RNG = "rng"
ZERO_INIT = "zero_init"
CONSTANT = "constant"
INTERNAL_ZERO_INIT = "internal_zero_init"
BOUNDARY = "boundary"
PARTIAL_WRITE = "partial_write"

BufferKind = Literal[
    "workspace",
    "param",
    "buffer",
    "input",
    "grad",
    "state",
    "output",
]


@dataclass(frozen=True)
class ValueRef:
    """一个值在 Buffer 中的布局。View 不单独分配。"""

    buffer: BufferId
    offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: str = "float32"
    device: str = "cpu"

    def __str__(self) -> str:
        return f"b{self.buffer}[{self.offset}]:{self.shape}:{self.strides}"


@dataclass
class BufferMeta:
    id: BufferId
    nbytes: int
    kind: BufferKind
    device: str
    dtype: str = "float32"
    # 只在 trace 期持有；Graph.snapshot() 后置空
    trace_storage: Any = field(default=None, compare=False, repr=False)


@dataclass
class DynamicScalar:
    """每步变化的运行时标量；不进 guard、不进 attrs。"""

    name: str
    dtype: str = "float32"
    value: float | int | None = None


@dataclass
class Prim:
    id: int
    kind: str
    inputs: tuple[ValueRef, ...] = ()
    outputs: tuple[ValueRef, ...] = ()
    inouts: tuple[ValueRef, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)
    dynamic: dict[str, DynamicScalar] = field(default_factory=dict)
    reads: frozenset[BufferId] = frozenset()
    writes: frozenset[BufferId] = frozenset()
    effects: frozenset[str] = frozenset()
    # 参数名 -> ValueRef；回放时按 backend 方法的位置参数顺序取值
    arg_values: dict[str, ValueRef] = field(default_factory=dict)
    origin: str = ""

    def __str__(self) -> str:
        parts = [f"p{self.id}", self.kind]
        for name, vr in self.arg_values.items():
            parts.append(f"{name}={vr}")
        for name, value in self.attrs.items():
            parts.append(f"{name}={value!r}")
        for name, dyn in self.dynamic.items():
            parts.append(f"{name}=${dyn.name}")
        if self.effects:
            parts.append("effects=" + ",".join(sorted(self.effects)))
        return " ".join(parts)


def covers_whole_buffer(vr: ValueRef, meta: BufferMeta) -> bool:
    """ValueRef 是否覆盖整个 Buffer（用于 partial_write 判定）。"""
    if vr.offset != 0:
        return False
    if not is_contiguous(vr.shape, vr.strides):
        return False
    return prod(vr.shape) * 4 == int(meta.nbytes)


@dataclass
class Graph:
    buffers: dict[BufferId, BufferMeta]
    prims: list[Prim]
    device: str
    dynamic_scalars: dict[str, DynamicScalar]
    # param/buffer 的真实 TensorImpl；input/grad/output 不放这里
    external_impls: dict[BufferId, Any] = field(default_factory=dict)
    inputs: list[BufferId] = field(default_factory=list)
    outputs: list[BufferId] = field(default_factory=list)
    saved: frozenset[BufferId] = frozenset()
    input_bindings: dict[BufferId, ValueRef] = field(default_factory=dict)
    grad_bindings: dict[str, tuple[BufferId, ValueRef]] = field(default_factory=dict)
    output_bindings: dict[BufferId, ValueRef] = field(default_factory=dict)
    param_names: dict[str, int] = field(default_factory=dict)
    backward_start: int = 0
    real_calls: int = 0
    recorded_calls: int = 0

    # ---- 标记边界 -----------------------------------------------------
    def mark_inputs(self, refs: Iterable[tuple[Any, ValueRef]]) -> None:
        for _, vr in refs:
            meta = self.buffers[vr.buffer]
            meta.kind = "input"
            self.input_bindings[vr.buffer] = vr
            self.inputs.append(vr.buffer)
            # 不持有 trace 期输入 storage
            self.external_impls.pop(vr.buffer, None)

    def mark_params(self, items: Iterable[tuple[str, Any, ValueRef]]) -> None:
        for name, param, vr in items:
            meta = self.buffers[vr.buffer]
            meta.kind = "param"
            self.param_names[name] = vr.buffer
            # 参数可能在 trace 期被 fill 过；确保 external binding 仍指向真实 impl
            self.external_impls[vr.buffer] = getattr(param, "_impl", param)

    def mark_grads(self, items: Iterable[tuple[str, Any, ValueRef]]) -> None:
        for name, _, vr in items:
            meta = self.buffers[vr.buffer]
            meta.kind = "grad"
            self.grad_bindings[name] = (vr.buffer, vr)

    def mark_outputs(self, refs: Iterable[tuple[Any, ValueRef]]) -> None:
        for _, vr in refs:
            meta = self.buffers[vr.buffer]
            meta.kind = "output"
            self.output_bindings[vr.buffer] = vr
            self.outputs.append(vr.buffer)

    # ---- 生命周期 -----------------------------------------------------
    def compute_saved(self) -> None:
        written_before: set[BufferId] = set()
        for prim in self.prims[: self.backward_start]:
            written_before |= prim.writes
        read_after: set[BufferId] = set()
        for prim in self.prims[self.backward_start :]:
            read_after |= prim.reads
        self.saved = frozenset(written_before & read_after)

    def snapshot(self) -> None:
        """只保留 metadata；释放 trace 期 storage 强引用。"""
        self.compute_saved()
        for meta in self.buffers.values():
            meta.trace_storage = None

    # ---- 调试 ---------------------------------------------------------
    def clone(self) -> "Graph":
        """S2 用：复制 metadata 与 prim 列表，不复制外部 TensorImpl/Storage。"""
        return Graph(
            buffers={bid: replace(meta) for bid, meta in self.buffers.items()},
            prims=list(self.prims),
            device=self.device,
            dynamic_scalars=dict(self.dynamic_scalars),
            external_impls=dict(self.external_impls),
            inputs=list(self.inputs),
            outputs=list(self.outputs),
            saved=self.saved,
            input_bindings=dict(self.input_bindings),
            grad_bindings=dict(self.grad_bindings),
            output_bindings=dict(self.output_bindings),
            param_names=dict(self.param_names),
            backward_start=self.backward_start,
            real_calls=self.real_calls,
            recorded_calls=self.recorded_calls,
        )

    def dump(self) -> str:
        lines = [
            f"graph device={self.device} buffers={len(self.buffers)} "
            f"prims={len(self.prims)} saved={sorted(self.saved)} "
            f"real_calls={self.real_calls} recorded_calls={self.recorded_calls}"
        ]
        for bid in sorted(self.buffers):
            meta = self.buffers[bid]
            lines.append(
                f"  b{bid} kind={meta.kind} nbytes={meta.nbytes} "
                f"device={meta.device} dtype={meta.dtype}"
            )
        for prim in self.prims:
            lines.append("  " + str(prim))
        return "\n".join(lines)


__all__ = [
    "BufferId",
    "BufferKind",
    "BufferMeta",
    "ValueRef",
    "DynamicScalar",
    "Prim",
    "Graph",
    "covers_whole_buffer",
    "PURE",
    "INPLACE",
    "ATOMIC_ACCUM",
    "RNG",
    "ZERO_INIT",
    "CONSTANT",
    "INTERNAL_ZERO_INIT",
    "BOUNDARY",
    "PARTIAL_WRITE",
]
