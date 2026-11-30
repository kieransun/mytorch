"""S2 DCE pass 的单测与真实图验证。"""

from __future__ import annotations

import numpy as np

from mytorch.ops.op_id import OpId
from mytorch.myxla import (
    ConstantFoldingPass,
    DCEPass,
    IdentityEliminationPass,
    PassManager,
    compile_train_step,
)
from mytorch.myxla.executable import Executable
from mytorch.myxla.ir import (
    ATOMIC_ACCUM,
    INPLACE,
    RNG,
    DynamicScalar,
    Prim,
)
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import (
    add_buffer,
    add_fill,
    add_map,
    new_graph,
    vr,
)


def _add_dropout_fw(graph, inp, out) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="dropout_fw",
            inputs=(inp,),
            outputs=(out,),
            attrs={"p": 0.1},
            dynamic={"seed": DynamicScalar("dropout_seed:0", "int32", 123)},
            reads=frozenset({inp.buffer}),
            writes=frozenset({out.buffer}),
            effects=frozenset({RNG}),
            arg_values={"out": out, "inp": inp},
        )
    )


def _add_sgd(graph, param, grad) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="sgd_step",
            inputs=(grad,),
            inouts=(param,),
            attrs={"lr": 0.1, "momentum": 0.0},
            reads=frozenset({param.buffer, grad.buffer}),
            writes=frozenset({param.buffer}),
            effects=frozenset({INPLACE}),
            arg_values={"param": param, "grad": grad},
        )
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


def _add_layernorm_bw(graph, dx, dgamma, dbeta, grad, inp, gamma, mean, var) -> None:
    inputs = (grad, inp, gamma, mean, var)
    inouts = (dgamma, dbeta)
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="layernorm_bw",
            inputs=inputs,
            outputs=(dx,),
            inouts=inouts,
            attrs={"eps": 1e-5},
            reads=frozenset(v.buffer for v in inputs + inouts),
            writes=frozenset(v.buffer for v in (dx,) + inouts),
            effects=frozenset({ATOMIC_ACCUM}),
            arg_values={
                "dx": dx,
                "dgamma": dgamma,
                "dbeta": dbeta,
                "grad": grad,
                "inp": inp,
                "gamma": gamma,
                "mean": mean,
                "var": var,
            },
        )
    )


def test_dead_chain_removed():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    vy = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, vx, 2.0)
    add_map(graph, vx, vy, OpId.NEG)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 2
    assert p.stats.removed_buffers == 2
    assert new.prims == []
    assert new.buffers == {}
    assert len(graph.prims) == 2  # 原图不变


def test_graph_output_kept():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    vy = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(vy.buffer)
    add_fill(graph, vx, 2.0)
    add_map(graph, vx, vy, OpId.NEG)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 0
    assert len(new.prims) == 2


def test_saved_kept():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    vy = vr(add_buffer(graph, (4,)), (4,))
    graph.saved = frozenset({vy.buffer})
    add_fill(graph, vx, 2.0)
    add_map(graph, vx, vy, OpId.NEG)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 0
    assert len(new.prims) == 2


def test_rng_kept_even_if_output_dead():
    graph = new_graph()
    vx = vr(add_buffer(graph, (4,)), (4,))
    vo = vr(add_buffer(graph, (4,)), (4,))
    add_fill(graph, vx, 1.0)
    _add_dropout_fw(graph, vx, vo)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 0
    assert len(new.prims) == 2
    assert any(prim.kind == "dropout_fw" for prim in new.prims)


def test_dead_inplace_removed():
    graph = new_graph()
    vp = vr(add_buffer(graph, (4,)), (4,))
    vg = vr(add_buffer(graph, (4,), kind="param"), (4,))
    _add_sgd(graph, vp, vg)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 1
    assert new.prims == []


def test_param_inplace_kept():
    graph = new_graph()
    vp = vr(add_buffer(graph, (4,), kind="param"), (4,))
    vg = vr(add_buffer(graph, (4,), kind="param"), (4,))
    _add_sgd(graph, vp, vg)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 0
    assert len(new.prims) == 1


def test_dead_atomic_removed():
    graph = new_graph()
    dw = vr(add_buffer(graph, (4,)), (4,))
    ids = vr(add_buffer(graph, (2,), kind="param"), (2,))
    grad = vr(add_buffer(graph, (2,), kind="param"), (2,))
    _add_scatter(graph, dw, ids, grad)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 1
    assert new.prims == []


def test_atomic_grad_and_zero_fill_kept():
    graph = new_graph()
    dw = vr(add_buffer(graph, (4,), kind="grad"), (4,))
    ids = vr(add_buffer(graph, (2,), kind="param"), (2,))
    grad = vr(add_buffer(graph, (2,), kind="param"), (2,))
    add_fill(graph, dw, 0.0)
    _add_scatter(graph, dw, ids, grad)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 0
    assert len(new.prims) == 2
    assert any(prim.kind == "fill" for prim in new.prims)


def test_layernorm_zero_fills_kept_when_dx_live():
    graph = new_graph()
    dx = vr(add_buffer(graph, (4,)), (4,))
    dgamma = vr(add_buffer(graph, (4,)), (4,))
    dbeta = vr(add_buffer(graph, (4,)), (4,))
    grad = vr(add_buffer(graph, (4,), kind="param"), (4,))
    inp = vr(add_buffer(graph, (4,), kind="param"), (4,))
    gamma = vr(add_buffer(graph, (4,), kind="param"), (4,))
    mean = vr(add_buffer(graph, (4,), kind="param"), (4,))
    var = vr(add_buffer(graph, (4,), kind="param"), (4,))
    out = vr(add_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(out.buffer)
    add_fill(graph, dgamma, 0.0)
    add_fill(graph, dbeta, 0.0)
    _add_layernorm_bw(graph, dx, dgamma, dbeta, grad, inp, gamma, mean, var)
    add_map(graph, dx, out, OpId.NEG)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 0
    assert sum(1 for prim in new.prims if prim.kind == "fill") == 2


def test_dead_layernorm_removed():
    graph = new_graph()
    dx = vr(add_buffer(graph, (4,)), (4,))
    dgamma = vr(add_buffer(graph, (4,)), (4,))
    dbeta = vr(add_buffer(graph, (4,)), (4,))
    grad = vr(add_buffer(graph, (4,), kind="param"), (4,))
    inp = vr(add_buffer(graph, (4,), kind="param"), (4,))
    gamma = vr(add_buffer(graph, (4,), kind="param"), (4,))
    mean = vr(add_buffer(graph, (4,), kind="param"), (4,))
    var = vr(add_buffer(graph, (4,), kind="param"), (4,))
    add_fill(graph, dgamma, 0.0)
    add_fill(graph, dbeta, 0.0)
    _add_layernorm_bw(graph, dx, dgamma, dbeta, grad, inp, gamma, mean, var)

    p = DCEPass()
    new = p.run(graph)
    assert p.stats.removed_prims == 3
    assert new.prims == []


def test_real_graph_end_to_end():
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
            [ConstantFoldingPass(), IdentityEliminationPass(), DCEPass()]
        )
        graph = manager.run(step.graph)
        assert manager.stats[-1].removed_prims >= 1
        assert manager.stats[-1].removed_buffers >= 1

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
