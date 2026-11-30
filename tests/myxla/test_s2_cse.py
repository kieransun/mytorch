"""S2 CSE pass 的单测与真实图验证。"""

from __future__ import annotations

import numpy as np

from mytorch.ops.op_id import OpId
from mytorch.myxla import (
    CSEPass,
    ConstantFoldingPass,
    DCEPass,
    IdentityEliminationPass,
    PassManager,
    compile_train_step,
)
from mytorch.myxla.executable import Executable
from mytorch.myxla.ir import ATOMIC_ACCUM, RNG, DynamicScalar, Prim
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import (
    add_buffer,
    add_fill,
    add_map,
    new_graph,
    vr,
)


def _add_scatter(graph, dw, ids, grad) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="scatter_add",
            inputs=(ids, grad),
            inouts=(dw,),
            reads=frozenset({dw.buffer, ids.buffer, grad.buffer}),
            writes=frozenset({dw.buffer}),
            effects=frozenset({ATOMIC_ACCUM}),
            arg_values={"dw": dw, "ids": ids, "grad": grad},
        )
    )


def _add_dropout(graph, inp, out) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="dropout_fw",
            inputs=(inp,),
            outputs=(out,),
            attrs={"p": 0.1},
            dynamic={"seed": DynamicScalar("dropout_seed:0", "int32", 1)},
            reads=frozenset({inp.buffer}),
            writes=frozenset({out.buffer}),
            effects=frozenset({RNG}),
            arg_values={"out": out, "inp": inp},
        )
    )


def _two_identical_maps():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    c1 = vr(add_buffer(graph, (4,)), (4,))
    c2 = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_map(graph, x, y2, OpId.NEG)
    add_map(graph, y1, c1, OpId.EXP)
    add_map(graph, y2, c2, OpId.EXP)
    return graph, x, y1, y2, c1, c2


def test_duplicate_map_merged():
    graph, x, y1, y2, _, _ = _two_identical_maps()
    p = CSEPass()
    new = p.run(graph)

    assert p.stats.cse_removed == 1
    assert p.stats.cse_rewritten_consumers == 1
    assert len(new.prims) == 3
    assert len(graph.prims) == 4
    assert new.prims[-1].arg_values["inp"] == y1
    assert y2.buffer not in [vr.buffer for prim in new.prims for vr in prim.outputs]


def test_cse_fixed_point_two_duplicates():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    w = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    z1 = vr(add_buffer(graph, (4,)), (4,))
    z2 = vr(add_buffer(graph, (4,)), (4,))
    c1 = vr(add_buffer(graph, (4,)), (4,))
    c2 = vr(add_buffer(graph, (4,)), (4,))
    c3 = vr(add_buffer(graph, (4,)), (4,))
    c4 = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_map(graph, x, y2, OpId.NEG)
    add_map(graph, w, z1, OpId.EXP)
    add_map(graph, w, z2, OpId.EXP)
    add_map(graph, y1, c1, OpId.NEG)
    add_map(graph, y2, c2, OpId.NEG)
    add_map(graph, z1, c3, OpId.NEG)
    add_map(graph, z2, c4, OpId.NEG)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 2
    assert len(new.prims) == 6


def test_skip_saved_output():
    graph, _, _, y2, _, _ = _two_identical_maps()
    graph.saved = frozenset({y2.buffer})
    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 4


def test_skip_graph_output():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(y2.buffer)
    c1 = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_map(graph, x, y2, OpId.NEG)
    add_map(graph, y1, c1, OpId.EXP)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 3


def test_skip_different_attrs():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    c2 = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_map(graph, x, y2, OpId.EXP)
    add_map(graph, y2, c2, OpId.NEG)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 3


def test_skip_different_input():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    z = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    c2 = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_map(graph, z, y2, OpId.NEG)
    add_map(graph, y2, c2, OpId.NEG)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0


def test_skip_input_written_between():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    c2 = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_fill(graph, x, 3.0)  # 覆盖输入
    add_map(graph, x, y2, OpId.NEG)
    add_map(graph, y2, c2, OpId.EXP)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 4


def test_skip_consumer_writes_canonical():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    grad = vr(add_buffer(graph, (4,), kind="param"), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_map(graph, x, y2, OpId.NEG)
    _add_scatter(graph, dw=y1, ids=y2, grad=grad)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 3


def test_skip_inout_use():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    grad = vr(add_buffer(graph, (4,), kind="param"), (4,))
    add_map(graph, x, y1, OpId.NEG)
    add_map(graph, x, y2, OpId.NEG)
    _add_scatter(graph, dw=y2, ids=y1, grad=grad)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0


def test_skip_view_alias_of_duplicate_output():
    graph, _, _, y2, _, _ = _two_identical_maps()
    alias = vr(y2.buffer, (2, 2))
    alias_out = vr(add_buffer(graph, (2, 2)), (2, 2))
    add_map(graph, alias, alias_out, OpId.NEG)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 5


def test_skip_inplace_candidate():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    c2 = vr(add_buffer(graph, (4,)), (4,))
    add_map(graph, x, x, OpId.NEG)  # out == inp
    add_map(graph, x, y2, OpId.NEG)
    add_map(graph, y2, c2, OpId.EXP)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 3


def test_skip_rng():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,), kind="param"), (4,))
    y1 = vr(add_buffer(graph, (4,)), (4,))
    y2 = vr(add_buffer(graph, (4,)), (4,))
    _add_dropout(graph, x, y1)
    _add_dropout(graph, x, y2)

    p = CSEPass()
    new = p.run(graph)
    assert p.stats.cse_removed == 0
    assert len(new.prims) == 2


def test_real_pipeline_end_to_end():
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
        manager = PassManager(
            [
                ConstantFoldingPass(),
                IdentityEliminationPass(),
                CSEPass(),
                DCEPass(),
            ]
        )
        graph = manager.run(step.graph)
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
