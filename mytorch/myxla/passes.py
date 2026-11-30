"""passes。

当前实现：
- ConstantFoldingPass：fill 常量 + 纯算术 -> fill；
- IdentityEliminationPass：x*1 / x/1 / x^1 / map(ID) / 同形 broadcast -> x。

两个 pass 都只在 metadata 上工作，不调用 CUDA，不生成 kernel。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from ..ops.op_id import OpId
from .ir import (
    BOUNDARY,
    CONSTANT,
    PARTIAL_WRITE,
    RNG,
    ZERO_INIT,
    Graph,
    Prim,
    ValueRef,
    covers_whole_buffer,
)
from .signatures import PRIM_SIGNATURES


@dataclass
class PassStats:
    name: str
    folded_constants: int = 0
    removed_identities: int = 0
    rewritten_consumers: int = 0
    removed_prims: int = 0
    removed_buffers: int = 0
    cse_removed: int = 0
    cse_rewritten_consumers: int = 0
    rounds: int = 0
    changed: bool = False


class Pass(Protocol):
    name: str
    stats: PassStats

    def run(self, graph: Graph) -> Graph:
        ...


class PassManager:
    """顺序执行 pass；每个 pass 自己暴露 stats。"""

    def __init__(self, passes=()):
        self.passes = list(passes)
        self.stats: list[PassStats] = []

    def run(self, graph: Graph) -> Graph:
        current = graph
        self.stats = []
        for p in self.passes:
            current = p.run(current)
            self.stats.append(p.stats)
        return current


class ConstantFoldingPass:
    name = "constant_folding"

    def __init__(self) -> None:
        self.stats = PassStats(name=self.name)

    def run(self, graph: Graph) -> Graph:
        out = graph.clone()
        total = 0
        rounds = 0
        max_rounds = max(1, len(out.prims) + 1)

        for r in range(max_rounds):
            rounds = r + 1
            const = _constant_buffers(out)
            changed = 0
            for i, prim in enumerate(out.prims):
                value = _folded_value(prim, const)
                if value is None:
                    continue
                if not _can_replace(prim, out):
                    continue
                out.prims[i] = _to_fill(prim, value)
                changed += 1
            total += changed
            if changed == 0:
                break

        self.stats = PassStats(
            name=self.name,
            folded_constants=total,
            rounds=rounds,
            changed=total > 0,
        )
        return out


class IdentityEliminationPass:
    name = "identity_elimination"

    def __init__(self) -> None:
        self.stats = PassStats(name=self.name)

    def run(self, graph: Graph) -> Graph:
        out = graph.clone()
        total = 0
        consumers = 0
        rounds = 0
        max_rounds = max(1, len(out.prims) + 1)

        for r in range(max_rounds):
            rounds = r + 1
            const = _constant_buffers(out)
            uses = _build_uses(out)
            writers = _build_writers(out)
            changed = False

            for i, prim in enumerate(out.prims):
                replacement = _identity_input(prim, const)
                if replacement is None:
                    continue
                if not _can_bypass(prim, replacement, i, out, uses, writers):
                    continue
                consumers += _bypass(prim, replacement, i, out, uses)
                total += 1
                changed = True
                # 一次只改一个，下一轮重建 uses/writers，避免索引失效
                break

            if not changed:
                break

        out.compute_saved()
        self.stats = PassStats(
            name=self.name,
            removed_identities=total,
            rewritten_consumers=consumers,
            rounds=rounds,
            changed=total > 0,
        )
        return out


class DCEPass:
    """删除无消费者、无外部副作用的纯节点，以及随之死掉的 Buffer。

    保护边界：
    - graph.outputs / graph.saved；
    - param/buffer/input/grad/state/output 这类外部状态；
    - bindings / external_impls 引用的 Buffer；
    - RNG / boundary 这类自身就是副作用的 primitive。
    """

    name = "dce"

    def __init__(self) -> None:
        self.stats = PassStats(name=self.name)

    def run(self, graph: Graph) -> Graph:
        out = graph.clone()
        removed_prims = 0
        rounds = 0

        while True:
            rounds += 1
            live = _live_prims(out)
            removed = sum(1 for value in live if not value)
            if removed == 0:
                break
            out.prims = [prim for prim, value in zip(out.prims, live) if value]
            out.compute_saved()
            removed_prims += removed

        out.compute_saved()
        protected = _protected_buffers(out)
        used = set(protected)
        for prim in out.prims:
            for vr in prim.inputs + prim.outputs + prim.inouts:
                used.add(vr.buffer)

        removed_buffers = 0
        for bid in list(out.buffers):
            if bid not in used:
                del out.buffers[bid]
                removed_buffers += 1

        self.stats = PassStats(
            name=self.name,
            removed_prims=removed_prims,
            removed_buffers=removed_buffers,
            rounds=rounds,
            changed=removed_prims > 0 or removed_buffers > 0,
        )
        return out


class CSEPass:
    """公共子表达式消除。

    只处理满足以下条件的 primitive：
    - 纯计算（effects 为空）、无 inout、无 dynamic；
    - 单输出、输出是 workspace、完整覆盖、唯一 writer、非 saved/output；
    - 输入 ValueRef 完全相同、attrs 相同、输出布局相同；
    - 从 canonical 到 duplicate 之间，输入 Buffer 没有被写过；
    - duplicate 的消费者都把它当 input 用，且不写 canonical 输出。
    """

    name = "cse"

    def __init__(self) -> None:
        self.stats = PassStats(name=self.name)

    def run(self, graph: Graph) -> Graph:
        out = graph.clone()
        total = 0
        rewritten = 0
        rounds = 0
        max_rounds = max(1, len(out.prims) + 1)

        for r in range(max_rounds):
            rounds = r + 1
            uses = _build_uses(out)
            writers = _build_writers(out)
            seen: dict[tuple, tuple[int, ValueRef]] = {}
            changed = False

            for i, prim in enumerate(out.prims):
                if not _cse_output_eligible(prim, i, out, writers):
                    continue
                key = _cse_key(prim)
                if key is None:
                    continue
                previous = seen.get(key)
                if previous is None:
                    seen[key] = (i, prim.outputs[0])
                    continue

                canonical_index, canonical_out = previous
                if not _can_cse(
                    prim, i, out, uses, canonical_index, canonical_out
                ):
                    continue
                rewritten += _replace_uses(prim, canonical_out, i, out, uses)
                total += 1
                changed = True
                break

            if not changed:
                break

        out.compute_saved()
        self.stats = PassStats(
            name=self.name,
            cse_removed=total,
            cse_rewritten_consumers=rewritten,
            rounds=rounds,
            changed=total > 0,
        )
        return out


# ---------------------------------------------------------------------------
# 常量事实
# ---------------------------------------------------------------------------

def _constant_buffers(graph: Graph) -> dict[int, float]:
    """BufferId -> uniform fill value。

    只有“唯一 writer 是完整 fill、且不是外部状态”的 Buffer 才是常量。
    """
    writers: dict[int, list[Prim]] = {}
    for prim in graph.prims:
        for bid in prim.writes:
            writers.setdefault(bid, []).append(prim)

    values: dict[int, float] = {}
    for bid, meta in graph.buffers.items():
        if meta.kind not in ("workspace", "output"):
            continue
        ws = writers.get(bid, ())
        if len(ws) != 1:
            continue
        prim = ws[0]
        if prim.kind != "fill":
            continue
        if len(prim.outputs) != 1 or prim.outputs[0].buffer != bid:
            continue
        if not covers_whole_buffer(prim.outputs[0], meta):
            continue
        value = prim.attrs.get("value")
        if value is None:
            continue
        values[bid] = float(value)
    return values


def _is_one(vr: ValueRef, const: dict[int, float]) -> bool:
    return vr.buffer in const and const[vr.buffer] == 1.0


def _identity_input(prim: Prim, const: dict[int, float]) -> ValueRef | None:
    if prim.kind == "map":
        inp = prim.arg_values.get("inp")
        if inp is None:
            return None
        op = prim.attrs.get("op_id")
        if op is None or int(op) != int(OpId.ID):
            return None
        return inp

    if prim.kind == "zip":
        a = prim.arg_values.get("a")
        b = prim.arg_values.get("b")
        if a is None or b is None:
            return None
        op = prim.attrs.get("op_id")
        if op is None:
            return None
        op = int(op)
        if op == int(OpId.MUL):
            if _is_one(b, const):
                return a
            if _is_one(a, const):
                return b
            return None
        if op == int(OpId.DIV):
            if _is_one(b, const):
                return a
            return None
        return None

    if prim.kind == "pow_scalar":
        inp = prim.arg_values.get("inp")
        scalar = prim.attrs.get("scalar")
        if inp is None or scalar is None:
            return None
        if float(scalar) != 1.0:
            return None
        return inp

    if prim.kind == "broadcast_to":
        return prim.arg_values.get("inp")

    return None


def _can_replace(prim: Prim, graph: Graph) -> bool:
    if len(prim.outputs) != 1 or prim.inouts or prim.dynamic:
        return False
    out = prim.outputs[0]
    meta = graph.buffers[out.buffer]
    if meta.kind not in ("workspace", "output"):
        return False
    if PARTIAL_WRITE in prim.effects:
        return False
    return covers_whole_buffer(out, meta)


def _folded_value(prim: Prim, const: dict[int, float]) -> float | None:
    if prim.kind == "map":
        inp = prim.arg_values.get("inp")
        if inp is None or inp.buffer not in const:
            return None
        op = prim.attrs.get("op_id")
        if op is None:
            return None
        op = int(op)
        value = np.float32(const[inp.buffer])
        if op == int(OpId.ID):
            return float(value)
        if op == int(OpId.NEG):
            return float(-value)
        return None

    if prim.kind == "zip":
        a = prim.arg_values.get("a")
        b = prim.arg_values.get("b")
        if a is None or b is None:
            return None
        if a.buffer not in const or b.buffer not in const:
            return None
        op = prim.attrs.get("op_id")
        if op is None:
            return None
        op = int(op)
        av = np.float32(const[a.buffer])
        bv = np.float32(const[b.buffer])
        if op == int(OpId.ADD):
            return float(np.float32(av + bv))
        if op == int(OpId.SUB):
            return float(np.float32(av - bv))
        if op == int(OpId.MUL):
            return float(np.float32(av * bv))
        if op == int(OpId.DIV):
            if bv == 0:
                return None
            return float(np.float32(av / bv))
        return None

    if prim.kind == "broadcast_to":
        inp = prim.arg_values.get("inp")
        if inp is None or inp.buffer not in const:
            return None
        return const[inp.buffer]

    if prim.kind == "pow_scalar":
        inp = prim.arg_values.get("inp")
        if inp is None or inp.buffer not in const:
            return None
        scalar = prim.attrs.get("scalar")
        if scalar is None or float(scalar) != 1.0:
            return None
        return const[inp.buffer]

    return None


def _to_fill(prim: Prim, value: float) -> Prim:
    out = prim.outputs[0]
    value = float(value)
    is_positive_zero = value == 0.0 and math.copysign(1.0, value) > 0.0
    effects = {ZERO_INIT} if is_positive_zero else {CONSTANT}
    return Prim(
        id=prim.id,
        kind="fill",
        outputs=(out,),
        attrs={"value": value},
        writes=frozenset({out.buffer}),
        effects=frozenset(effects),
        arg_values={"out": out},
    )


# ---------------------------------------------------------------------------
# 恒等消除事实与改写
# ---------------------------------------------------------------------------


def _build_uses(graph: Graph) -> dict[ValueRef, list[tuple[int, Prim, str]]]:
    uses: dict[ValueRef, list[tuple[int, Prim, str]]] = {}
    for i, prim in enumerate(graph.prims):
        for name, vr in prim.arg_values.items():
            uses.setdefault(vr, []).append((i, prim, name))
    return uses


def _build_writers(graph: Graph) -> dict[int, list[int]]:
    writers: dict[int, list[int]] = {}
    for i, prim in enumerate(graph.prims):
        for bid in prim.writes:
            writers.setdefault(bid, []).append(i)
    return writers


def _layout_equal(a: ValueRef, b: ValueRef) -> bool:
    return (
        a.shape == b.shape
        and a.strides == b.strides
        and a.offset == b.offset
        and a.dtype == b.dtype
        and a.device == b.device
    )


def _can_bypass(
    prim: Prim,
    replacement: ValueRef,
    index: int,
    graph: Graph,
    uses: dict[ValueRef, list[tuple[int, Prim, str]]],
    writers: dict[int, list[int]],
) -> bool:
    if len(prim.outputs) != 1 or prim.inouts or prim.dynamic:
        return False
    out = prim.outputs[0]
    if replacement.buffer == out.buffer:
        return False
    meta = graph.buffers[out.buffer]
    if meta.kind != "workspace":
        return False
    if out.buffer in graph.outputs or out.buffer in graph.saved:
        return False
    if not covers_whole_buffer(out, meta):
        return False
    if writers.get(out.buffer, ()) != [index]:
        return False
    if not _layout_equal(replacement, out):
        return False

    use_list = [(ci, consumer, name) for ci, consumer, name in uses.get(out, ()) if ci != index]
    if not use_list:
        return False

    for ci, consumer, arg_name in use_list:
        if ci <= index:
            return False
        sig = PRIM_SIGNATURES.get(consumer.kind)
        if sig is None or arg_name not in sig.inputs:
            return False
        if replacement.buffer in consumer.writes:
            return False
        for j in range(index + 1, ci):
            if replacement.buffer in graph.prims[j].writes:
                return False
    return True


def _bypass(
    prim: Prim,
    replacement: ValueRef,
    index: int,
    graph: Graph,
    uses: dict[ValueRef, list[tuple[int, Prim, str]]],
) -> int:
    out = prim.outputs[0]
    by_consumer: dict[int, tuple[Prim, list[str]]] = {}
    for ci, consumer, arg_name in uses.get(out, ()):
        if ci == index:
            continue
        if ci not in by_consumer:
            by_consumer[ci] = (consumer, [])
        by_consumer[ci][1].append(arg_name)

    for ci in sorted(by_consumer, reverse=True):
        consumer, arg_names = by_consumer[ci]
        new_inputs = tuple(
            replacement if vr == out else vr for vr in consumer.inputs
        )
        new_arg_values = dict(consumer.arg_values)
        for name in arg_names:
            new_arg_values[name] = replacement
        new_reads = frozenset(v.buffer for v in new_inputs) | frozenset(
            v.buffer for v in consumer.inouts
        )
        graph.prims[ci] = replace(
            consumer,
            inputs=new_inputs,
            reads=new_reads,
            arg_values=new_arg_values,
        )

    del graph.prims[index]
    return len(by_consumer)


def _cse_output_eligible(
    prim: Prim, index: int, graph: Graph, writers: dict[int, list[int]]
) -> bool:
    if len(prim.outputs) != 1 or prim.inouts or prim.dynamic or prim.effects:
        return False
    out = prim.outputs[0]
    meta = graph.buffers[out.buffer]
    if meta.kind != "workspace":
        return False
    if out.buffer in _protected_buffers(graph):
        return False
    if any(vr.buffer == out.buffer for vr in prim.inputs):
        return False
    if not covers_whole_buffer(out, meta):
        return False
    return writers.get(out.buffer, ()) == [index]


def _cse_key(prim: Prim) -> tuple | None:
    attrs: list[tuple[str, object]] = []
    for name in sorted(prim.attrs):
        value = prim.attrs[name]
        if value is not None and not isinstance(value, (bool, int, float, str)):
            return None
        attrs.append((name, value))
    out = prim.outputs[0]
    return (
        prim.kind,
        tuple(prim.inputs),
        tuple(attrs),
        out.shape,
        out.strides,
        out.dtype,
        out.device,
    )


def _can_cse(
    prim: Prim,
    index: int,
    graph: Graph,
    uses: dict[ValueRef, list[tuple[int, Prim, str]]],
    canonical_index: int,
    canonical_out: ValueRef,
) -> bool:
    out = prim.outputs[0]
    use_list = [u for u in uses.get(out, ()) if u[0] != index]
    if not use_list:
        return False

    # 输出 Buffer 的其它 view 不能被读/写，否则删掉 duplicate 会留下未定义数据。
    for ci in range(index + 1, len(graph.prims)):
        for vr in graph.prims[ci].arg_values.values():
            if vr.buffer == out.buffer and vr != out:
                return False

    input_buffers = {vr.buffer for vr in prim.inputs}
    for j in range(canonical_index, index):
        if graph.prims[j].writes & input_buffers:
            return False

    for ci, consumer, arg_name in use_list:
        if ci <= index:
            return False
        sig = PRIM_SIGNATURES.get(consumer.kind)
        if sig is None or arg_name not in sig.inputs:
            return False
        if canonical_out.buffer in consumer.writes:
            return False
    return True


def _replace_uses(
    prim: Prim,
    replacement: ValueRef,
    index: int,
    graph: Graph,
    uses: dict[ValueRef, list[tuple[int, Prim, str]]],
) -> int:
    out = prim.outputs[0]
    by_consumer: dict[int, tuple[Prim, list[str]]] = {}
    for ci, consumer, arg_name in uses.get(out, ()):
        if ci == index:
            continue
        if ci not in by_consumer:
            by_consumer[ci] = (consumer, [])
        by_consumer[ci][1].append(arg_name)

    for ci in sorted(by_consumer, reverse=True):
        consumer, arg_names = by_consumer[ci]
        new_inputs = tuple(
            replacement if vr == out else vr for vr in consumer.inputs
        )
        new_arg_values = dict(consumer.arg_values)
        for name in arg_names:
            new_arg_values[name] = replacement
        new_reads = frozenset(v.buffer for v in new_inputs) | frozenset(
            v.buffer for v in consumer.inouts
        )
        graph.prims[ci] = replace(
            consumer,
            inputs=new_inputs,
            reads=new_reads,
            arg_values=new_arg_values,
        )

    del graph.prims[index]
    return len(by_consumer)


def _protected_buffers(graph: Graph) -> set[int]:
    protected = set(graph.outputs) | set(graph.saved) | set(graph.inputs)
    for bid, meta in graph.buffers.items():
        if meta.kind in ("param", "buffer", "input", "grad", "state", "output"):
            protected.add(bid)
    protected |= set(graph.input_bindings)
    protected |= set(graph.output_bindings)
    protected |= {bid for bid, _ in graph.grad_bindings.values()}
    protected |= set(graph.external_impls)
    protected |= set(graph.param_names.values())
    return protected


def _live_prims(graph: Graph) -> list[bool]:
    live_buffers = set(_protected_buffers(graph))
    live = [False] * len(graph.prims)
    changed = True
    while changed:
        changed = False
        for i, prim in enumerate(graph.prims):
            if live[i]:
                continue
            must_live = bool(prim.effects & {RNG, BOUNDARY})
            if not must_live:
                must_live = any(bid in live_buffers for bid in prim.writes)
            if not must_live:
                continue
            live[i] = True
            changed = True
            for bid in prim.reads:
                if bid not in live_buffers:
                    live_buffers.add(bid)
                    changed = True
    return live


__all__ = [
    "Pass",
    "PassStats",
    "PassManager",
    "ConstantFoldingPass",
    "IdentityEliminationPass",
    "DCEPass",
    "CSEPass",
]
