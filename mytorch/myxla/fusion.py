"""layout / fusion 候选生成、合法性与 cost stub。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..ops.matmul_layout import dense_matmul_kind
from ..ops.op_id import OpId
from .ir import (
    ATOMIC_ACCUM,
    BOUNDARY,
    INPLACE,
    RNG,
    Graph,
    Prim,
    ValueRef,
)

BLOCKING_EFFECTS = frozenset({RNG, INPLACE, ATOMIC_ACCUM, BOUNDARY})
EXTERNAL_WRITE_KINDS = frozenset({"param", "buffer", "input", "grad", "state"})


@dataclass(frozen=True)
class FusedGroup:
    kind: str
    prim_ids: tuple[int, ...]
    inputs: tuple[ValueRef, ...]
    outputs: tuple[ValueRef, ...]
    saved_outputs: tuple[ValueRef, ...] = ()


@dataclass(frozen=True)
class LayoutRequirement:
    prim_id: int
    operand: str
    kind: str
    reason: str


@dataclass(frozen=True)
class FusionCost:
    kind: str
    prim_ids: tuple[int, ...]
    intermediate_bytes: int
    materialized_bytes: int
    net_bytes: int


@dataclass(frozen=True)
class RejectedCandidate:
    kind: str
    prim_ids: tuple[int, ...]
    reason: str


@dataclass
class FusionPlan:
    fused_groups: tuple[FusedGroup, ...]
    layout_requirements: tuple[LayoutRequirement, ...]
    costs: tuple[FusionCost, ...]
    rejected: tuple[RejectedCandidate, ...]

    def summary(self) -> dict:
        return {
            "fused_groups": len(self.fused_groups),
            "kinds": sorted({g.kind for g in self.fused_groups}),
            "layout_requirements": len(self.layout_requirements),
            "net_bytes": sum(c.net_bytes for c in self.costs),
            "rejected": len(self.rejected),
        }


def _writers(graph: Graph) -> dict[int, list[Prim]]:
    writers: dict[int, list[Prim]] = defaultdict(list)
    for prim in graph.prims:
        for bid in prim.writes:
            writers[bid].append(prim)
    return writers


def _readers(graph: Graph) -> dict[int, list[Prim]]:
    readers: dict[int, list[Prim]] = defaultdict(list)
    for prim in graph.prims:
        for bid in prim.reads:
            readers[bid].append(prim)
    return readers


def _pure(prim: Prim) -> bool:
    return not (prim.effects & BLOCKING_EFFECTS)


def _op(prim: Prim) -> int | None:
    value = prim.attrs.get("op_id")
    return int(value) if value is not None else None


def _single_writer(writers: dict[int, list[Prim]], bid: int) -> Prim | None:
    prims = writers.get(bid, [])
    return prims[0] if len(prims) == 1 else None


def _value_ref(graph: Graph, bid: int) -> ValueRef:
    """取 buffer 的规范 ValueRef（整块、连续）；缺失时按 nbytes 造一维视图。"""
    for prim in graph.prims:
        for vr in prim.outputs + prim.inouts:
            if vr.buffer == bid and vr.offset == 0:
                return vr
    nbytes = int(graph.buffers[bid].nbytes)
    return ValueRef(
        buffer=bid,
        offset=0,
        shape=(nbytes // 4,),
        strides=(1,),
        dtype=graph.buffers[bid].dtype,
        device=graph.buffers[bid].device,
    )


def _materialize(
    graph: Graph,
    readers: dict[int, list[Prim]],
    written: set[int],
    prim_ids: tuple[int, ...],
) -> tuple[tuple[ValueRef, ...], tuple[ValueRef, ...]]:
    """返回 (outputs, saved_outputs)。

    组内写出的 buffer 只要被组外读取、是 saved 或图输出，就必须物化。
    """
    inside = set(prim_ids)
    outputs: list[ValueRef] = []
    saved: list[ValueRef] = []
    for bid in sorted(written):
        external = any(p.id not in inside for p in readers.get(bid, ()))
        if not (external or bid in graph.saved or bid in graph.outputs):
            continue
        vr = _value_ref(graph, bid)
        outputs.append(vr)
        if bid in graph.saved:
            saved.append(vr)
    return tuple(outputs), tuple(saved)


def _finalize(
    graph: Graph,
    kind: str,
    prims: tuple[Prim, ...],
    writers: dict[int, list[Prim]],
    readers: dict[int, list[Prim]],
) -> tuple[FusedGroup | None, FusionCost | None, RejectedCandidate | None]:
    prim_ids = tuple(p.id for p in prims)
    written = {bid for p in prims for bid in p.writes}

    for prim in prims:
        if not _pure(prim):
            return None, None, RejectedCandidate(kind, prim_ids, "effect_not_fusable")
        if not prim.writes:
            return None, None, RejectedCandidate(kind, prim_ids, "no_output")
        for bid in prim.writes:
            if graph.buffers[bid].kind in EXTERNAL_WRITE_KINDS:
                return None, None, RejectedCandidate(
                    kind, prim_ids, f"writes_external_buffer:b{bid}"
                )
            if len(writers.get(bid, ())) != 1:
                return None, None, RejectedCandidate(
                    kind, prim_ids, f"multi_writer:b{bid}"
                )

    group_inputs: list[ValueRef] = []
    seen: set[int] = set()
    for prim in prims:
        for vr in prim.arg_values.values():
            if vr.buffer in written or vr.buffer in seen:
                continue
            seen.add(vr.buffer)
            group_inputs.append(vr)

    outputs, saved = _materialize(graph, readers, written, prim_ids)
    if not outputs:
        return None, None, RejectedCandidate(kind, prim_ids, "no_materialized_output")

    internal_reads = {bid for p in prims for bid in p.reads}
    eliminated = {bid for bid in written if all(vr.buffer != bid for vr in outputs)}
    read_saved_bytes = sum(
        int(graph.buffers[bid].nbytes)
        for bid in written
        if bid in internal_reads
    )
    write_saved_bytes = sum(int(graph.buffers[bid].nbytes) for bid in eliminated)
    net = read_saved_bytes + write_saved_bytes
    if net <= 0:
        return None, None, RejectedCandidate(kind, prim_ids, "cost_not_positive")

    group = FusedGroup(
        kind=kind,
        prim_ids=prim_ids,
        inputs=tuple(group_inputs),
        outputs=outputs,
        saved_outputs=saved,
    )
    cost = FusionCost(
        kind=kind,
        prim_ids=prim_ids,
        intermediate_bytes=sum(int(graph.buffers[bid].nbytes) for bid in written),
        materialized_bytes=sum(int(graph.buffers[bid].nbytes) for bid in written)
        - write_saved_bytes,
        net_bytes=net,
    )
    return group, cost, None


def _residual_layernorm_candidates(
    graph: Graph, writers: dict[int, list[Prim]]
) -> list[tuple[str, tuple[Prim, ...]]]:
    out = []
    for prim in graph.prims:
        if prim.kind != "layernorm_fw":
            continue
        inp = prim.arg_values.get("inp")
        if inp is None:
            continue
        add = _single_writer(writers, inp.buffer)
        if add is None or add.kind != "zip":
            continue
        if _op(add) != int(OpId.ADD) or len(add.inputs) != 2:
            continue
        if add.outputs[0].buffer != inp.buffer:
            continue
        out.append(("layernorm_residual_fw", (add, prim)))
    return out


def _bias_gelu_candidates(
    graph: Graph, writers: dict[int, list[Prim]]
) -> list[tuple[str, tuple[Prim, ...]]]:
    out = []
    for prim in graph.prims:
        if prim.kind != "map" or _op(prim) != int(OpId.GELU):
            continue
        inp = prim.arg_values.get("inp")
        if inp is None:
            continue
        add = _single_writer(writers, inp.buffer)
        if add is None or add.kind != "zip" or _op(add) != int(OpId.ADD):
            continue
        shapes = sorted(len(vr.shape) for vr in add.inputs)
        if len(shapes) != 2 or shapes[0] != 1 or shapes[1] < 2:
            continue
        out.append(("bias_gelu", (add, prim)))
    return out


def _softmax_scale_candidates(
    graph: Graph, writers: dict[int, list[Prim]]
) -> list[tuple[str, tuple[Prim, ...]]]:
    out = []
    for prim in graph.prims:
        if prim.kind != "attn_softmax_fw":
            continue
        inp = prim.arg_values.get("inp")
        if inp is None:
            continue
        scale = _single_writer(writers, inp.buffer)
        if scale is None or scale.kind != "zip" or _op(scale) != int(OpId.MUL):
            continue
        if len(scale.inputs) != 2:
            continue
        if not any(len(vr.shape) == 0 for vr in scale.inputs):
            continue
        out.append(("attn_softmax_scale_fw", (scale, prim)))
    return out


def _layout_requirements(
    graph: Graph, writers: dict[int, list[Prim]]
) -> tuple[LayoutRequirement, ...]:
    requirements: list[LayoutRequirement] = []
    for prim in graph.prims:
        if prim.kind != "matmul":
            continue
        for operand in ("a", "b"):
            vr = prim.arg_values.get(operand)
            if vr is None:
                continue
            copy = _single_writer(writers, vr.buffer)
            if copy is not None and copy.kind == "map" and _op(copy) == int(OpId.ID):
                src = copy.arg_values.get("inp")
                if src is not None and dense_matmul_kind(src.shape, src.strides) is not None:
                    requirements.append(
                        LayoutRequirement(
                            prim_id=prim.id,
                            operand=operand,
                            kind="reuse_source_layout",
                            reason=f"copy_removable:p{copy.id}",
                        )
                    )
                    continue
            if dense_matmul_kind(vr.shape, vr.strides) == 1:
                requirements.append(
                    LayoutRequirement(
                        prim_id=prim.id,
                        operand=operand,
                        kind="transposed",
                        reason="column_major_dense",
                    )
                )
    return tuple(requirements)


def plan_fusions(graph: Graph) -> FusionPlan:
    """生成 layout/fusion 候选；非法或 cost 不划算的进入 rejected。"""
    writers = _writers(graph)
    readers = _readers(graph)

    groups: list[FusedGroup] = []
    costs: list[FusionCost] = []
    rejected: list[RejectedCandidate] = []
    claimed: set[int] = set()

    for finder in (
        _residual_layernorm_candidates,
        _bias_gelu_candidates,
        _softmax_scale_candidates,
    ):
        for kind, prims in finder(graph, writers):
            prim_ids = tuple(p.id for p in prims)
            if claimed & set(prim_ids):
                continue
            group, cost, reject = _finalize(
                graph, kind, prims, writers, readers
            )
            if reject is not None:
                rejected.append(reject)
                continue
            assert group is not None and cost is not None
            groups.append(group)
            costs.append(cost)
            claimed.update(prim_ids)

    groups.sort(key=lambda g: g.prim_ids)
    costs.sort(key=lambda c: c.prim_ids)
    return FusionPlan(
        fused_groups=tuple(groups),
        layout_requirements=_layout_requirements(graph, writers),
        costs=tuple(costs),
        rejected=tuple(rejected),
    )


__all__ = [
    "FusedGroup",
    "LayoutRequirement",
    "FusionCost",
    "RejectedCandidate",
    "FusionPlan",
    "plan_fusions",
]
