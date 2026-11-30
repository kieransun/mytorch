"""Buffer 级 liveness 与逻辑分配计划。

分配单位是 BufferId，不是 ValueRef；View 共享同一个 Buffer。
外部状态（param/buffer/input/grad/state/output）不进入 workspace slot；
workspace Buffer 按 live range 复用 slot，saved Buffer 强制保活到图末尾。
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import Graph

PERSISTENT_KINDS = frozenset(
    {"param", "buffer", "input", "grad", "state", "output"}
)
WORKSPACE_KIND = "workspace"


class PlanError(RuntimeError):
    """liveness / allocation 不一致。"""


@dataclass(frozen=True)
class BufferLiveRange:
    buffer: int
    kind: str
    nbytes: int
    first_def: int
    last_use: int
    live_start: int
    live_end: int
    persistent: bool


@dataclass
class LivenessInfo:
    ranges: dict[int, BufferLiveRange]
    peak_live_bytes: int

    def live_at(self, index: int) -> set[int]:
        return {
            bid
            for bid, r in self.ranges.items()
            if r.live_start <= index <= r.live_end
        }

    def summary(self) -> dict:
        return {
            "buffers": len(self.ranges),
            "workspace_buffers": sum(1 for r in self.ranges.values() if not r.persistent),
            "peak_live_bytes": self.peak_live_bytes,
        }


@dataclass(frozen=True)
class BufferAllocation:
    buffer: int
    kind: str
    slot: int | None
    offset: int
    nbytes: int


@dataclass
class AllocationPlan:
    allocations: dict[int, BufferAllocation]
    slot_sizes: tuple[int, ...]
    peak_workspace_bytes: int
    peak_live_bytes: int
    persistent_bytes: int

    @property
    def workspace_slots(self) -> int:
        return len(self.slot_sizes)

    def allocation(self, buffer: int) -> BufferAllocation:
        return self.allocations[buffer]

    def validate(self, graph: Graph) -> None:
        for bid, meta in graph.buffers.items():
            allocation = self.allocations.get(bid)
            if allocation is None:
                raise PlanError(f"buffer b{bid} has no allocation")
            if allocation.kind != meta.kind:
                raise PlanError(
                    f"b{bid} kind mismatch: plan={allocation.kind} graph={meta.kind}"
                )
            if allocation.nbytes != int(meta.nbytes):
                raise PlanError(
                    f"b{bid} nbytes mismatch: plan={allocation.nbytes} graph={meta.nbytes}"
                )
            if meta.kind in PERSISTENT_KINDS:
                if allocation.slot is not None:
                    raise PlanError(f"persistent b{bid} must not have a workspace slot")
            else:
                if allocation.slot is None:
                    raise PlanError(f"workspace b{bid} has no slot")
                if not (0 <= allocation.slot < len(self.slot_sizes)):
                    raise PlanError(f"b{bid} slot {allocation.slot} is out of range")
                if self.slot_sizes[allocation.slot] < allocation.nbytes:
                    raise PlanError(f"slot {allocation.slot} is too small for b{bid}")
        for bid in graph.inputs + graph.outputs:
            if bid not in self.allocations:
                raise PlanError(f"graph boundary b{bid} has no allocation")
        for bid, _ in graph.grad_bindings.values():
            if bid not in self.allocations:
                raise PlanError(f"grad binding b{bid} has no allocation")

    def summary(self) -> dict:
        return {
            "workspace_slots": self.workspace_slots,
            "slot_sizes": list(self.slot_sizes),
            "peak_workspace_bytes": self.peak_workspace_bytes,
            "peak_live_bytes": self.peak_live_bytes,
            "persistent_bytes": self.persistent_bytes,
        }


def analyze_liveness(graph: Graph) -> LivenessInfo:
    n = len(graph.prims)
    first_def: dict[int, int] = {}
    last_use: dict[int, int] = {}

    for i, prim in enumerate(graph.prims):
        for bid in prim.writes:
            first_def[bid] = min(first_def.get(bid, i), i)
        for bid in prim.reads | prim.writes:
            last_use[bid] = max(last_use.get(bid, i), i)

    ranges: dict[int, BufferLiveRange] = {}
    events: list[tuple[int, int]] = []

    for bid, meta in graph.buffers.items():
        persistent = meta.kind in PERSISTENT_KINDS
        fd = first_def.get(bid, -1)
        lu = last_use.get(bid, -1)
        if persistent:
            live_start = 0
            live_end = max(0, n - 1)
        else:
            live_start = fd if fd >= 0 else 0
            live_end = lu if lu >= 0 else live_start
            if bid in graph.saved:
                live_end = max(live_end, n - 1)
            if live_end < live_start:
                live_end = live_start

        ranges[bid] = BufferLiveRange(
            buffer=bid,
            kind=meta.kind,
            nbytes=int(meta.nbytes),
            first_def=fd,
            last_use=lu,
            live_start=live_start,
            live_end=live_end,
            persistent=persistent,
        )
        if not persistent and meta.nbytes > 0 and live_end >= live_start:
            events.append((live_start, int(meta.nbytes)))
            events.append((live_end + 1, -int(meta.nbytes)))

    events.sort()
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)

    return LivenessInfo(ranges=ranges, peak_live_bytes=peak)


def allocate_buffers(graph: Graph, liveness: LivenessInfo) -> AllocationPlan:
    allocations: dict[int, BufferAllocation] = {}
    slot_ends: list[int] = []
    slot_sizes: list[int] = []
    persistent_bytes = 0

    for bid, rng in liveness.ranges.items():
        if rng.persistent:
            allocations[bid] = BufferAllocation(
                buffer=bid,
                kind=rng.kind,
                slot=None,
                offset=0,
                nbytes=rng.nbytes,
            )
            persistent_bytes += rng.nbytes
            continue

    workspace = sorted(
        (r for r in liveness.ranges.values() if not r.persistent),
        key=lambda r: (r.live_start, r.live_end, r.buffer),
    )
    for rng in workspace:
        slot = None
        for sid, end in enumerate(slot_ends):
            if end < rng.live_start:
                slot = sid
                break
        if slot is None:
            slot = len(slot_ends)
            slot_ends.append(-1)
            slot_sizes.append(0)
        slot_ends[slot] = max(slot_ends[slot], rng.live_end)
        slot_sizes[slot] = max(slot_sizes[slot], rng.nbytes)
        allocations[rng.buffer] = BufferAllocation(
            buffer=rng.buffer,
            kind=rng.kind,
            slot=slot,
            offset=0,
            nbytes=rng.nbytes,
        )

    plan = AllocationPlan(
        allocations=allocations,
        slot_sizes=tuple(slot_sizes),
        peak_workspace_bytes=sum(slot_sizes),
        peak_live_bytes=liveness.peak_live_bytes,
        persistent_bytes=persistent_bytes,
    )
    plan.validate(graph)
    return plan


__all__ = [
    "PERSISTENT_KINDS",
    "WORKSPACE_KIND",
    "PlanError",
    "BufferLiveRange",
    "LivenessInfo",
    "BufferAllocation",
    "AllocationPlan",
    "analyze_liveness",
    "allocate_buffers",
]
