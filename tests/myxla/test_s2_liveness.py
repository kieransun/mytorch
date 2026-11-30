"""S2 liveness / allocation / LoweringPlan 测试。"""

from __future__ import annotations

from mytorch.ops.op_id import OpId
from mytorch.myxla import (
    PlanError,
    allocate_buffers,
    analyze_liveness,
    build_lowering_plan,
    compile_train_step,
)
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import (
    add_buffer,
    add_fill,
    add_map,
    add_zip,
    new_graph,
    vr,
)


def test_non_overlapping_workspace_buffers_reuse_slot():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y = vr(add_buffer(graph, (4,)), (4,))
    z = vr(add_buffer(graph, (4,)), (4,))
    out = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(out.buffer)

    add_fill(graph, x, 2.0)
    add_map(graph, x, y, OpId.NEG)
    add_map(graph, y, z, OpId.EXP)
    add_map(graph, z, out, OpId.NEG)

    liveness = analyze_liveness(graph)
    assert liveness.ranges[x.buffer].live_start == 0
    assert liveness.ranges[x.buffer].live_end == 1
    assert liveness.ranges[y.buffer].live_start == 1
    assert liveness.ranges[y.buffer].live_end == 2
    assert liveness.ranges[z.buffer].live_start == 2
    assert liveness.ranges[z.buffer].live_end == 3
    assert liveness.peak_live_bytes == 32

    plan = build_lowering_plan(graph)
    a = plan.allocation_plan
    assert a.allocations[x.buffer].slot == a.allocations[z.buffer].slot
    assert a.allocations[y.buffer].slot != a.allocations[x.buffer].slot
    assert a.peak_workspace_bytes == 32
    assert a.peak_live_bytes == 32
    plan.validate()


def test_overlapping_workspace_buffers_get_separate_slots():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y = vr(add_buffer(graph, (4,)), (4,))
    z = vr(add_buffer(graph, (4,)), (4,))
    out = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(out.buffer)

    add_fill(graph, x, 1.0)
    add_fill(graph, y, 2.0)
    add_zip(graph, x, y, z, OpId.MUL)
    add_map(graph, z, out, OpId.NEG)

    plan = build_lowering_plan(graph)
    a = plan.allocation_plan
    slots = {
        a.allocations[x.buffer].slot,
        a.allocations[y.buffer].slot,
        a.allocations[z.buffer].slot,
    }
    assert len(slots) == 3
    assert a.peak_workspace_bytes == 48
    assert a.peak_live_bytes == 48


def test_saved_buffer_spans_to_graph_end():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y = vr(add_buffer(graph, (4,)), (4,))
    w = vr(add_buffer(graph, (4,)), (4,))
    out = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(out.buffer)
    graph.saved = frozenset({x.buffer})

    add_fill(graph, x, 2.0)
    add_map(graph, x, y, OpId.NEG)
    add_fill(graph, w, 3.0)
    add_map(graph, w, out, OpId.NEG)

    liveness = analyze_liveness(graph)
    assert liveness.ranges[x.buffer].last_use == 1
    assert liveness.ranges[x.buffer].live_end == 3

    plan = build_lowering_plan(graph)
    a = plan.allocation_plan
    assert a.allocations[x.buffer].slot != a.allocations[w.buffer].slot


def test_persistent_buffers_not_in_workspace_slots():
    graph = new_graph()
    param = vr(add_buffer(graph, (4,), kind="param"), (4,))
    inp = vr(add_buffer(graph, (4,), kind="input"), (4,))
    grad = vr(add_buffer(graph, (4,), kind="grad"), (4,))
    out = vr(add_buffer(graph, (4,), kind="output"), (4,))
    ws = vr(add_buffer(graph, (4,)), (4,))
    graph.outputs.append(out.buffer)

    add_map(graph, param, ws, OpId.NEG)
    add_map(graph, ws, out, OpId.NEG)

    plan = build_lowering_plan(graph)
    a = plan.allocation_plan
    for boundary in (param, inp, grad, out):
        assert a.allocations[boundary.buffer].slot is None
    assert a.allocations[ws.buffer].slot is not None
    assert a.persistent_bytes == 16 * 4
    assert a.peak_workspace_bytes == 16


def test_views_share_one_buffer_allocation():
    graph = new_graph()
    b = add_buffer(graph, (4,))
    v1 = vr(b, (4,))
    v2 = vr(b, (2, 2))
    out = vr(add_buffer(graph, (2, 2), kind="output"), (2, 2))
    graph.outputs.append(out.buffer)

    add_fill(graph, v1, 1.0)
    add_map(graph, v2, out, OpId.NEG)

    liveness = analyze_liveness(graph)
    assert len(liveness.ranges) == 2  # b + output
    plan = build_lowering_plan(graph)
    assert len(plan.allocation_plan.allocations) == len(graph.buffers)


def test_real_decoderlm_plan():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch)
    try:
        plan = step.plan
        assert plan is not None
        assert plan.optimized_graph is step.graph
        assert len(plan.allocation_plan.allocations) == len(step.graph.buffers)
        assert plan.workspace_slots < plan.workspace_buffers
        assert plan.allocation_plan.peak_workspace_bytes > 0
        assert plan.allocation_plan.persistent_bytes > 0
        assert plan.summary()["passes"] == [
            "constant_folding",
            "identity_elimination",
            "cse",
            "dce",
        ]
        assert "LoweringPlan" in plan.dump()
        assert step.stats().extra["peak_workspace_bytes"] == (
            plan.allocation_plan.peak_workspace_bytes
        )
        assert step.explain()["plan"]["workspace_slots"] == plan.workspace_slots
        plan.validate()
    finally:
        step.close()


def test_optimize_false_still_builds_plan():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch, optimize=False)
    try:
        assert step.plan is not None
        assert step.plan.pass_stats == ()
        assert len(step.plan.optimized_graph.prims) == 92
        step.plan.validate()
    finally:
        step.close()


def test_plan_validate_rejects_missing_allocation():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    out = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(out.buffer)
    add_fill(graph, x, 1.0)
    add_map(graph, x, out, OpId.NEG)

    plan = build_lowering_plan(graph)
    del plan.allocation_plan.allocations[out.buffer]
    try:
        plan.validate()
    except (PlanError, ValueError):
        pass
    else:
        raise AssertionError("validate should reject missing allocation")
