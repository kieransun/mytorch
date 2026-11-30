"""S2 恒等消除 pass 的单测与真实图验证。"""

from __future__ import annotations

from mytorch.ops.op_id import OpId
from mytorch.myxla import (
    ConstantFoldingPass,
    IdentityEliminationPass,
    PassManager,
    compile_train_step,
)
from mytorch.myxla.executable import Executable
from mytorch.myxla.ir import ATOMIC_ACCUM, Graph, Prim
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import (
    add_broadcast,
    add_buffer,
    add_fill,
    add_map,
    add_pow,
    add_zip,
    new_graph,
    vr,
)


def _identity_mul_one_graph():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, vo, OpId.MUL)
    add_map(graph, vo, vc, OpId.NEG)
    return graph, vx, v1, vo, vc


def test_mul_one_bypass():
    graph, vx, _, vo, _ = _identity_mul_one_graph()
    p = IdentityEliminationPass()
    new = p.run(graph)

    assert graph.prims[1].kind == "zip"
    assert len(new.prims) == 2
    assert new.prims[-1].kind == "map"
    assert new.prims[-1].arg_values["inp"] == vx
    assert p.stats.removed_identities == 1
    assert p.stats.rewritten_consumers == 1
    assert vo.buffer not in [v.buffer for p in new.prims for v in p.outputs]


def test_mul_one_commutative():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, v1, vx, vo, OpId.MUL)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 2
    assert new.prims[-1].arg_values["inp"] == vx


def test_div_one_bypass():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, vo, OpId.DIV)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 2
    assert new.prims[-1].arg_values["inp"] == vx


def test_map_id_bypass():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, vx, vo, OpId.ID)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 1
    assert new.prims[-1].kind == "map"
    assert new.prims[-1].arg_values["inp"] == vx


def test_pow_one_bypass():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_pow(graph, vx, vo, 1.0)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 1
    assert new.prims[-1].arg_values["inp"] == vx


def test_same_shape_broadcast_bypass():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_broadcast(graph, vx, vo)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 1
    assert new.prims[-1].arg_values["inp"] == vx


def test_skip_add_zero():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v0 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v0, 0.0)
    add_zip(graph, vx, v0, vo, OpId.ADD)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 3
    assert any(p.kind == "zip" for p in new.prims)


def test_skip_mul_two():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v2 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v2, 2.0)
    add_zip(graph, vx, v2, vo, OpId.MUL)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 3


def test_skip_saved_output():
    graph, _, _, vo, _ = _identity_mul_one_graph()
    graph.saved = frozenset({vo.buffer})

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 3


def test_skip_graph_output():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(vo.buffer)
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, vo, OpId.MUL)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 2
    assert any(p.kind == "zip" for p in new.prims)


def test_skip_layout_mismatch():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,), nbytes=32), (4,), strides=(2,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, vo, OpId.MUL)
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 3


def test_skip_overwrite_between_identity_and_consumer():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, vo, OpId.MUL)
    add_fill(graph, vx, 3.0)  # 覆盖 x
    add_map(graph, vo, vc, OpId.NEG)

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 4
    assert any(p.kind == "zip" for p in new.prims)


def test_skip_consumer_writes_replacement():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    vg = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, vo, OpId.MUL)
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="scatter_add",
            inputs=(vo, vg),
            inouts=(vx,),
            reads=frozenset({vo.buffer, vg.buffer}),
            writes=frozenset({vx.buffer}),
            effects=frozenset({ATOMIC_ACCUM}),
            arg_values={"dw": vx, "ids": vo, "grad": vg},
        )
    )

    new = IdentityEliminationPass().run(graph)
    assert len(new.prims) == 3
    assert any(p.kind == "zip" for p in new.prims)


def test_multiple_consumers_are_rewritten():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    vo = vr(add_buffer(graph, (4,)), (4,))
    c1 = vr(add_buffer(graph, (4,)), (4,))
    c2 = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, vo, OpId.MUL)
    add_map(graph, vo, c1, OpId.NEG)
    add_map(graph, vo, c2, OpId.EXP)

    p = IdentityEliminationPass()
    new = p.run(graph)
    assert len(new.prims) == 3
    assert p.stats.rewritten_consumers == 2
    assert all(
        prim.arg_values.get("inp") == vx
        for prim in new.prims
        if prim.kind == "map"
    )


def test_fixed_point_nested_identities():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    mid = vr(add_buffer(graph, (4,)), (4,))
    out = vr(add_buffer(graph, (4,)), (4,))
    vc = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, mid, OpId.MUL)
    add_zip(graph, mid, v1, out, OpId.MUL)
    add_map(graph, out, vc, OpId.NEG)

    p = IdentityEliminationPass()
    new = p.run(graph)
    assert len(new.prims) == 2
    assert p.stats.removed_identities == 2
    assert new.prims[-1].arg_values["inp"] == vx


def test_pass_manager_with_constant_folding():
    graph = new_graph()
    a = vr(add_buffer(graph, (4,)), (4,))
    b = vr(add_buffer(graph, (4,)), (4,))
    mid = vr(add_buffer(graph, (4,)), (4,))
    const_out = vr(add_buffer(graph, (4,)), (4,))
    vx = vr(add_buffer(graph, (4,), kind="param"), (4,))
    v1 = vr(add_buffer(graph, ()), ())
    id_out = vr(add_buffer(graph, (4,)), (4,))
    id_consumer = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, a, 2.0)
    add_fill(graph, b, 3.0)
    add_zip(graph, a, b, mid, OpId.MUL)
    add_map(graph, mid, const_out, OpId.NEG)
    add_fill(graph, v1, 1.0)
    add_zip(graph, vx, v1, id_out, OpId.MUL)
    add_map(graph, id_out, id_consumer, OpId.NEG)

    manager = PassManager([ConstantFoldingPass(), IdentityEliminationPass()])
    new = manager.run(graph)
    assert manager.stats[0].folded_constants >= 2
    assert manager.stats[1].removed_identities == 1
    assert new.prims[-1].arg_values["inp"] == vx


def test_real_s1_graph_removes_root_grad_identity():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch, optimize=False)
    try:
        before = len(step.graph.prims)
        p = IdentityEliminationPass()
        new = p.run(step.graph)
        assert p.stats.removed_identities >= 1
        assert len(new.prims) < before
    finally:
        step.close()


def test_optimized_graph_replay_matches_eager():
    import numpy as np

    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()

    model.zero_grad()
    eager_loss = loss_fn(model, batch)
    eager_loss.backward()
    eager_value = float(eager_loss.item())
    eager_grads = {
        name: p.grad.to_numpy().copy() for name, p in model.named_parameters()
    }
    model.zero_grad()

    step = compile_train_step(model, loss_fn, batch, optimize=False)
    try:
        graph = PassManager([ConstantFoldingPass(), IdentityEliminationPass()]).run(
            step.graph
        )
        exe = Executable(graph, model, loss_fn)
        try:
            exe.load_batch(batch)
            replay_loss = float(exe.step().item())
            assert np.allclose(replay_loss, eager_value, rtol=1e-6, atol=1e-6)
            for name, p in model.named_parameters():
                assert np.allclose(
                    p.grad.to_numpy(), eager_grads[name], rtol=1e-5, atol=1e-6
                )
        finally:
            exe.close()
    finally:
        step.close()
