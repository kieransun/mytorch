"""S3-1 slot arena：replay 零分配、slot 存储复用与数值一致。"""

from __future__ import annotations

import numpy as np
import pytest

from mytorch.ops.op_id import OpId
from mytorch.myxla import Executable, TraceError, build_lowering_plan, compile_train_step
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import add_buffer, add_fill, add_map, new_graph, vr


def _eager_step(model, batch, loss_fn):
    model.zero_grad()
    loss = loss_fn(model, batch)
    loss.backward()
    grads = {name: p.grad.to_numpy().copy() for name, p in model.named_parameters()}
    return float(loss.item()), grads


def _workspace_impls(step) -> dict[int, list]:
    plan = step.plan
    grouped: dict[int, list] = {}
    for value_ref, impl in step.impls.items():
        allocation = plan.allocation_plan.allocations.get(value_ref.buffer)
        if allocation is not None and allocation.slot is not None:
            grouped.setdefault(value_ref.buffer, []).append(impl)
    return grouped


def _chain_graph():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y = vr(add_buffer(graph, (4,)), (4,))
    z = vr(add_buffer(graph, (4,)), (4,))
    out = vr(add_buffer(graph, (4,)), (4,))
    graph.mark_outputs([(None, out)])

    add_fill(graph, x, 2.0)
    add_map(graph, x, y, OpId.NEG)
    add_map(graph, y, z, OpId.EXP)
    add_map(graph, z, out, OpId.NEG)
    return graph, (x, y, z, out)


def test_real_replay_zero_allocs_and_matches_eager():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    eager_loss, eager_grads = _eager_step(model, batch, loss_fn)
    model.zero_grad()

    step = compile_train_step(model, loss_fn, batch)
    try:
        assert step.plan is not None
        plan = step.plan
        step.load_batch(batch)
        loss = float(step.step().item())

        stats = step.stats()
        assert stats.allocs_in_replay == 0
        assert stats.workspace_bytes == plan.allocation_plan.peak_workspace_bytes
        assert len(step.slot_storages) == plan.workspace_slots
        assert step.explain()["arena_slots"] == plan.workspace_slots

        assert np.allclose(loss, eager_loss, rtol=1e-6, atol=1e-6)
        for name, p in model.named_parameters():
            assert np.allclose(
                p.grad.to_numpy(), eager_grads[name], rtol=1e-5, atol=1e-6
            )
    finally:
        step.close()


def test_workspace_buffers_share_slot_storage_object():
    model = make_model()
    step = compile_train_step(model, make_loss_fn(), make_batch())
    try:
        plan = step.plan
        step.load_batch(make_batch())
        step.step()

        grouped = _workspace_impls(step)
        allocations = plan.allocation_plan.allocations
        by_slot: dict[int, set[int]] = {}
        for bid, impls in grouped.items():
            slot = allocations[bid].slot
            by_slot.setdefault(slot, set()).add(bid)
            for impl in impls:
                assert impl.storage is step.slot_storages[slot]

        shared = [bids for bids in by_slot.values() if len(bids) > 1]
        assert shared, "real plan should reuse at least one slot"
        for slot, bids in by_slot.items():
            if len(bids) > 1:
                storages = {
                    impl.storage for bid in bids for impl in grouped[bid]
                }
                assert len(storages) == 1

        distinct = {step.slot_storages[slot] for slot in by_slot}
        assert len(distinct) == len(by_slot)
    finally:
        step.close()


def test_plan_arena_reuses_slot_for_non_overlapping_buffers():
    graph, (x, y, z, out) = _chain_graph()
    plan = build_lowering_plan(graph)
    slots = {bid: plan.allocation_plan.allocations[bid].slot for bid in (x.buffer, y.buffer, z.buffer)}
    assert slots[x.buffer] == slots[z.buffer]
    assert slots[y.buffer] != slots[x.buffer]

    step = Executable(graph, make_model(), make_loss_fn(), plan=plan)
    try:
        step.step()
        assert step.stats().allocs_in_replay == 0
        assert step.stats().workspace_bytes == 32
        assert step.impls[x].storage is step.impls[z].storage
        assert step.impls[x].storage is not step.impls[y].storage
        assert np.allclose(
            step.impls[out].numpy_view(), np.full((4,), -np.exp(-2.0))
        )
    finally:
        step.close()
        assert step.slot_storages == []


def test_without_plan_workspace_is_lazily_allocated():
    graph, (x, y, z, _) = _chain_graph()
    step = Executable(graph, make_model(), make_loss_fn())
    try:
        step.step()
        assert step.slot_storages == []
        assert step.stats().allocs_in_replay == 3
        assert step.stats().workspace_bytes == 48
        assert step.impls[x].storage is not step.impls[z].storage
    finally:
        step.close()


def test_plan_must_describe_executable_graph():
    raw, _ = _chain_graph()
    other, _ = _chain_graph()
    plan = build_lowering_plan(raw)
    with pytest.raises(TraceError):
        Executable(other, make_model(), make_loss_fn(), plan=plan)
