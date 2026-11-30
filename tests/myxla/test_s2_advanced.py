"""S2 advanced：layout / fusion 候选、合法性与 cost stub。"""

from __future__ import annotations

import pytest

from mytorch.ops.op_id import OpId
from mytorch.myxla import (
    FusedGroup,
    LayoutRequirement,
    build_lowering_plan,
    compile_train_step,
    plan_fusions,
)
from mytorch.myxla.ir import Prim
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import (
    add_buffer,
    add_fill,
    add_map,
    add_zip,
    new_graph,
    vr,
)


def _add_layernorm(graph, inp, out):
    prim = Prim(
        id=len(graph.prims),
        kind="layernorm_fw",
        inputs=(inp,),
        outputs=(out,),
        reads=frozenset({inp.buffer}),
        writes=frozenset({out.buffer}),
        arg_values={"out": out, "inp": inp},
    )
    graph.prims.append(prim)
    return prim


def _add_softmax(graph, inp, out, *, mask_future=True):
    prim = Prim(
        id=len(graph.prims),
        kind="attn_softmax_fw",
        inputs=(inp,),
        outputs=(out,),
        attrs={"mask_future": bool(mask_future)},
        reads=frozenset({inp.buffer}),
        writes=frozenset({out.buffer}),
        arg_values={"out": out, "inp": inp},
    )
    graph.prims.append(prim)
    return prim


def _add_matmul(graph, a, b, out):
    prim = Prim(
        id=len(graph.prims),
        kind="matmul",
        inputs=(a, b),
        outputs=(out,),
        reads=frozenset({a.buffer, b.buffer}),
        writes=frozenset({out.buffer}),
        arg_values={"out": out, "a": a, "b": b},
    )
    graph.prims.append(prim)
    return prim


def _softmax_scale_graph():
    graph = new_graph()
    scores = vr(add_buffer(graph, (4, 4)), (4, 4))
    scalar = vr(add_buffer(graph, (), nbytes=4), ())
    scaled = vr(add_buffer(graph, (4, 4)), (4, 4))
    probs = vr(add_buffer(graph, (4, 4)), (4, 4))
    graph.mark_outputs([(None, probs)])

    add_fill(graph, scores, 1.0)
    add_fill(graph, scalar, 0.5)
    add_zip(graph, scores, scalar, scaled, OpId.MUL)
    _add_softmax(graph, scaled, probs)
    return graph, (scores, scalar, scaled, probs)


def test_real_graph_has_layout_and_fusion_candidates():
    step = compile_train_step(make_model(), make_loss_fn(), make_batch())
    try:
        fusion = plan_fusions(step.graph)
        plan = step.plan

        kinds = [g.kind for g in fusion.fused_groups]
        assert kinds.count("layernorm_residual_fw") == 3
        assert kinds.count("bias_gelu") == 1
        assert kinds.count("attn_softmax_scale_fw") == 1
        assert fusion.rejected == ()

        assert plan.fused_groups == fusion.fused_groups
        assert plan.layout_requirements == fusion.layout_requirements
        assert len(plan.layout_requirements) > 0
        assert all(r.kind == "transposed" for r in plan.layout_requirements)

        assert plan.summary()["fused_groups"] == len(plan.fused_groups)
        assert plan.summary()["layout_requirements"] == len(plan.layout_requirements)
        assert "fused layernorm_residual_fw" in plan.dump()
        assert "layout p" in plan.dump()
        plan.validate()

        assert plan_fusions(step.graph).summary() == fusion.summary()
    finally:
        step.close()


def test_real_fusion_groups_materialize_saved_outputs():
    step = compile_train_step(make_model(), make_loss_fn(), make_batch())
    try:
        fusion = plan_fusions(step.graph)
        saved = set(step.graph.saved)
        prims_by_id = {p.id: p for p in step.graph.prims}
        for group in fusion.fused_groups:
            written = set()
            for pid in group.prim_ids:
                written |= prims_by_id[pid].writes
            saved_in_group = written & saved
            assert {vr.buffer for vr in group.saved_outputs} == saved_in_group
            assert all(
                vr.buffer in step.plan.allocation_plan.allocations
                for vr in group.saved_outputs
            )
        for cost in fusion.costs:
            assert cost.net_bytes > 0
    finally:
        step.close()


def test_softmax_scale_candidate_has_cost_and_saved_output():
    graph, (scores, scalar, scaled, probs) = _softmax_scale_graph()
    fusion = plan_fusions(graph)

    assert len(fusion.fused_groups) == 1
    group = fusion.fused_groups[0]
    assert group.kind == "attn_softmax_scale_fw"
    assert group.prim_ids == (2, 3)
    assert {vr.buffer for vr in group.inputs} == {scores.buffer, scalar.buffer}
    assert [vr.buffer for vr in group.outputs] == [probs.buffer]
    assert group.saved_outputs == ()
    assert fusion.costs[0].net_bytes == 2 * int(graph.buffers[scaled.buffer].nbytes)

    plan = build_lowering_plan(graph)
    assert plan.fused_groups == fusion.fused_groups
    plan.validate()


def test_softmax_scale_requires_scalar_multiply():
    graph = new_graph()
    scores = vr(add_buffer(graph, (4, 4)), (4, 4))
    other = vr(add_buffer(graph, (4, 4)), (4, 4))
    scaled = vr(add_buffer(graph, (4, 4)), (4, 4))
    probs = vr(add_buffer(graph, (4, 4)), (4, 4))
    graph.mark_outputs([(None, probs)])

    add_fill(graph, scores, 1.0)
    add_fill(graph, other, 2.0)
    add_zip(graph, scores, other, scaled, OpId.ADD)
    _add_softmax(graph, scaled, probs)

    fusion = plan_fusions(graph)
    assert fusion.fused_groups == ()


def test_bias_gelu_requires_broadcast_bias():
    graph = new_graph()
    a = vr(add_buffer(graph, (4, 4)), (4, 4))
    b = vr(add_buffer(graph, (4, 4)), (4, 4))
    added = vr(add_buffer(graph, (4, 4)), (4, 4))
    out = vr(add_buffer(graph, (4, 4)), (4, 4))
    graph.mark_outputs([(None, out)])

    add_fill(graph, a, 1.0)
    add_fill(graph, b, 2.0)
    add_zip(graph, a, b, added, OpId.ADD)
    add_map(graph, added, out, OpId.GELU)

    fusion = plan_fusions(graph)
    assert all(g.kind != "bias_gelu" for g in fusion.fused_groups)


def test_bias_gelu_accepts_bias_broadcast_graph():
    graph = new_graph()
    mat = vr(add_buffer(graph, (4, 4)), (4, 4))
    bias = vr(add_buffer(graph, (4,)), (4,))
    added = vr(add_buffer(graph, (4, 4)), (4, 4))
    out = vr(add_buffer(graph, (4, 4)), (4, 4))
    graph.mark_outputs([(None, out)])
    graph.saved = frozenset({added.buffer})
    add_zip(graph, mat, bias, added, OpId.ADD)
    add_map(graph, added, out, OpId.GELU)

    fusion = plan_fusions(graph)
    assert [g.kind for g in fusion.fused_groups] == ["bias_gelu"]
    group = fusion.fused_groups[0]
    assert {vr.buffer for vr in group.saved_outputs} == {added.buffer}
    assert fusion.costs[0].net_bytes == int(graph.buffers[added.buffer].nbytes)


def test_residual_ln_requires_add_producer():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y = vr(add_buffer(graph, (4,)), (4,))
    ln_out = vr(add_buffer(graph, (4,)), (4,))
    graph.mark_outputs([(None, ln_out)])

    add_fill(graph, x, 1.0)
    add_map(graph, x, y, OpId.NEG)
    _add_layernorm(graph, y, ln_out)

    assert plan_fusions(graph).fused_groups == ()


def test_residual_ln_marks_residual_stream_as_saved_output():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y = vr(add_buffer(graph, (4,)), (4,))
    added = vr(add_buffer(graph, (4,)), (4,))
    ln_out = vr(add_buffer(graph, (4,)), (4,))
    graph.mark_outputs([(None, ln_out)])
    graph.saved = frozenset({added.buffer})

    add_fill(graph, x, 1.0)
    add_fill(graph, y, 2.0)
    add_zip(graph, x, y, added, OpId.ADD)
    _add_layernorm(graph, added, ln_out)

    fusion = plan_fusions(graph)
    assert [g.kind for g in fusion.fused_groups] == ["layernorm_residual_fw"]
    group = fusion.fused_groups[0]
    assert {vr.buffer for vr in group.saved_outputs} == {added.buffer}
    assert {vr.buffer for vr in group.outputs} == {added.buffer, ln_out.buffer}


def test_fusion_rejects_writes_to_external_buffer():
    graph = new_graph()
    x = vr(add_buffer(graph, (4, 4)), (4, 4))
    y = vr(add_buffer(graph, (4,)), (4,))
    added = vr(add_buffer(graph, (4, 4), kind="param"), (4, 4))
    out = vr(add_buffer(graph, (4, 4)), (4, 4))
    graph.mark_outputs([(None, out)])

    add_fill(graph, x, 1.0)
    add_fill(graph, y, 2.0)
    add_zip(graph, x, y, added, OpId.ADD)
    add_map(graph, added, out, OpId.GELU)

    fusion = plan_fusions(graph)
    assert fusion.fused_groups == ()
    assert len(fusion.rejected) == 1
    assert fusion.rejected[0].kind == "bias_gelu"
    assert fusion.rejected[0].reason.startswith("writes_external_buffer")


def test_layout_requirement_for_transposed_matmul_operand():
    graph = new_graph()
    a = vr(add_buffer(graph, (4, 4)), (4, 4))
    b = vr(add_buffer(graph, (4, 4)), (4, 4), strides=(1, 4))
    out = vr(add_buffer(graph, (4, 4)), (4, 4))
    graph.mark_outputs([(None, out)])

    add_fill(graph, a, 1.0)
    add_fill(graph, b, 2.0)
    matmul = _add_matmul(graph, a, b, out)

    fusion = plan_fusions(graph)
    assert fusion.layout_requirements == (
        LayoutRequirement(
            prim_id=matmul.id,
            operand="b",
            kind="transposed",
            reason="column_major_dense",
        ),
    )


def test_layout_requirement_for_removable_id_copy():
    graph = new_graph()
    src = vr(add_buffer(graph, (4, 4)), (4, 4))
    copied = vr(add_buffer(graph, (4, 4)), (4, 4))
    b = vr(add_buffer(graph, (4, 4)), (4, 4))
    out = vr(add_buffer(graph, (4, 4)), (4, 4))
    graph.mark_outputs([(None, out)])

    add_fill(graph, src, 1.0)
    copy = add_map(graph, src, copied, OpId.ID)
    add_fill(graph, b, 2.0)
    matmul = _add_matmul(graph, copied, b, out)

    fusion = plan_fusions(graph)
    assert fusion.layout_requirements == (
        LayoutRequirement(
            prim_id=matmul.id,
            operand="a",
            kind="reuse_source_layout",
            reason=f"copy_removable:p{copy.id}",
        ),
    )


def test_plan_validate_rejects_unknown_fused_prim():
    graph, _ = _softmax_scale_graph()
    plan = build_lowering_plan(graph)
    plan.fused_groups = (
        FusedGroup(kind="bogus", prim_ids=(999,), inputs=(), outputs=()),
    )
    with pytest.raises(ValueError, match="unknown prims"):
        plan.validate()
