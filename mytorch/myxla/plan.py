"""LoweringPlan。"""

from __future__ import annotations

from dataclasses import dataclass

from .fusion import FusedGroup, LayoutRequirement, plan_fusions
from .ir import Graph
from .liveness import (
    PERSISTENT_KINDS,
    AllocationPlan,
    allocate_buffers,
    analyze_liveness,
)


@dataclass
class LoweringPlan:
    optimized_graph: Graph
    allocation_plan: AllocationPlan
    fused_groups: tuple[FusedGroup, ...] = ()
    layout_requirements: tuple[LayoutRequirement, ...] = ()
    pass_stats: tuple[dict, ...] = ()

    @property
    def external_bindings(self) -> dict[int, str]:
        return {
            bid: meta.kind
            for bid, meta in self.optimized_graph.buffers.items()
            if meta.kind in PERSISTENT_KINDS
        }

    @property
    def output_bindings(self) -> dict:
        return dict(self.optimized_graph.output_bindings)

    @property
    def dynamic_scalar_bindings(self) -> dict[str, str]:
        return {
            name: dyn.dtype
            for name, dyn in self.optimized_graph.dynamic_scalars.items()
        }

    @property
    def effects(self) -> frozenset[str]:
        effects: set[str] = set()
        for prim in self.optimized_graph.prims:
            effects |= prim.effects
        return frozenset(effects)

    @property
    def workspace_buffers(self) -> int:
        return sum(
            1
            for meta in self.optimized_graph.buffers.values()
            if meta.kind not in PERSISTENT_KINDS
        )

    @property
    def workspace_slots(self) -> int:
        return self.allocation_plan.workspace_slots

    def validate(self) -> None:
        self.allocation_plan.validate(self.optimized_graph)
        for bid in self.optimized_graph.saved:
            if bid not in self.allocation_plan.allocations:
                raise ValueError(f"saved buffer b{bid} has no allocation")
        prim_ids = {p.id for p in self.optimized_graph.prims}
        for group in self.fused_groups:
            missing = set(group.prim_ids) - prim_ids
            if not group.prim_ids or missing:
                raise ValueError(
                    f"fused group {group.kind} references unknown prims {sorted(missing)}"
                )
            for vr in group.saved_outputs:
                if vr.buffer not in self.allocation_plan.allocations:
                    raise ValueError(
                        f"fused group {group.kind} saved b{vr.buffer} has no allocation"
                    )
        for req in self.layout_requirements:
            if req.prim_id not in prim_ids:
                raise ValueError(
                    f"layout requirement references unknown prim {req.prim_id}"
                )

    def summary(self) -> dict:
        return {
            "prims": len(self.optimized_graph.prims),
            "buffers": len(self.optimized_graph.buffers),
            "workspace_buffers": self.workspace_buffers,
            "workspace_slots": self.workspace_slots,
            "peak_workspace_bytes": self.allocation_plan.peak_workspace_bytes,
            "peak_live_bytes": self.allocation_plan.peak_live_bytes,
            "persistent_bytes": self.allocation_plan.persistent_bytes,
            "saved": len(self.optimized_graph.saved),
            "fused_groups": len(self.fused_groups),
            "layout_requirements": len(self.layout_requirements),
            "passes": [p.get("name") for p in self.pass_stats],
            "effects": sorted(self.effects),
        }

    def dump(self) -> str:
        lines = [
            "LoweringPlan "
            f"prims={len(self.optimized_graph.prims)} "
            f"buffers={len(self.optimized_graph.buffers)} "
            f"workspace_slots={self.workspace_slots} "
            f"peak_workspace_bytes={self.allocation_plan.peak_workspace_bytes} "
            f"persistent_bytes={self.allocation_plan.persistent_bytes}"
        ]
        for bid in sorted(self.allocation_plan.allocations):
            a = self.allocation_plan.allocations[bid]
            lines.append(
                f"  b{bid} kind={a.kind} slot={a.slot} "
                f"offset={a.offset} nbytes={a.nbytes}"
            )
        for group in self.fused_groups:
            saved = [str(vr) for vr in group.saved_outputs]
            lines.append(f"  fused {group.kind} prims={group.prim_ids} saved={saved}")
        for req in self.layout_requirements:
            lines.append(
                f"  layout p{req.prim_id}.{req.operand} kind={req.kind} "
                f"reason={req.reason}"
            )
        return "\n".join(lines)


def build_seed_slots(graph: Graph) -> dict[int, int]:
    """dropout fw/bw 的 device seed slot 绑定（prim.id -> slot）。

    同一个 DynamicScalar 只占一个 slot；fw/bw 共享它，graph 内读同一地址，
    保证同一份 mask。eager/replay 走 host seed，不依赖此映射。
    """
    slots: dict[int, int] = {}
    dynamic_slots: dict[int, int] = {}
    for prim in graph.prims:
        dyn = prim.dynamic.get("seed")
        if dyn is None:
            continue
        key = id(dyn)
        slot = dynamic_slots.get(key)
        if slot is None:
            slot = len(dynamic_slots)
            dynamic_slots[key] = slot
        slots[prim.id] = slot
    return slots


def build_lowering_plan(
    graph: Graph, pass_stats: list[dict] | None = None
) -> LoweringPlan:
    liveness = analyze_liveness(graph)
    allocation = allocate_buffers(graph, liveness)
    fusion_plan = plan_fusions(graph)
    plan = LoweringPlan(
        optimized_graph=graph,
        allocation_plan=allocation,
        fused_groups=fusion_plan.fused_groups,
        layout_requirements=fusion_plan.layout_requirements,
        pass_stats=tuple(pass_stats or ()),
    )
    plan.validate()
    return plan


__all__ = ["LoweringPlan", "build_lowering_plan", "build_seed_slots"]
