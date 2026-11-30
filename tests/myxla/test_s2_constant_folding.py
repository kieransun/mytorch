"""S2 常量折叠 pass 的单测与端到端 smoke。"""

from __future__ import annotations

import math

from mytorch.core.shape import strides_from_shape
from mytorch.ops.op_id import OpId
from mytorch.myxla import ConstantFoldingPass, PassManager, compile_train_step
from mytorch.myxla.ir import CONSTANT, ZERO_INIT, BufferMeta, Graph, Prim, ValueRef
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model


def _new_graph() -> Graph:
    return Graph(buffers={}, prims=[], device="cpu", dynamic_scalars={})


def _buffer(graph: Graph, shape, *, kind: str = "workspace", nbytes=None) -> int:
    bid = len(graph.buffers)
    if nbytes is None:
        nbytes = max(1, math.prod(shape)) * 4
    graph.buffers[bid] = BufferMeta(
        id=bid,
        nbytes=int(nbytes),
        kind=kind,  # type: ignore[arg-type]
        device="cpu",
        dtype="float32",
    )
    return bid


def _vr(bid: int, shape) -> ValueRef:
    shape = tuple(shape)
    return ValueRef(
        buffer=bid,
        offset=0,
        shape=shape,
        strides=strides_from_shape(shape),
        dtype="float32",
        device="cpu",
    )


def _fill(graph: Graph, vr: ValueRef, value: float) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="fill",
            outputs=(vr,),
            attrs={"value": float(value)},
            writes=frozenset({vr.buffer}),
            effects=frozenset({ZERO_INIT if value == 0 else CONSTANT}),
            arg_values={"out": vr},
        )
    )


def _map(graph: Graph, inp: ValueRef, out: ValueRef, op: OpId) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="map",
            inputs=(inp,),
            outputs=(out,),
            attrs={"op_id": int(op)},
            reads=frozenset({inp.buffer}),
            writes=frozenset({out.buffer}),
            arg_values={"out": out, "inp": inp},
        )
    )


def _zip(graph: Graph, a: ValueRef, b: ValueRef, out: ValueRef, op: OpId) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="zip",
            inputs=(a, b),
            outputs=(out,),
            attrs={"op_id": int(op)},
            reads=frozenset({a.buffer, b.buffer}),
            writes=frozenset({out.buffer}),
            arg_values={"out": out, "a": a, "b": b},
        )
    )


def _broadcast(graph: Graph, inp: ValueRef, out: ValueRef) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="broadcast_to",
            inputs=(inp,),
            outputs=(out,),
            reads=frozenset({inp.buffer}),
            writes=frozenset({out.buffer}),
            arg_values={"out": out, "inp": inp},
        )
    )


def _pow(graph: Graph, inp: ValueRef, out: ValueRef, scalar: float) -> None:
    graph.prims.append(
        Prim(
            id=len(graph.prims),
            kind="pow_scalar",
            inputs=(inp,),
            outputs=(out,),
            attrs={"scalar": float(scalar)},
            reads=frozenset({inp.buffer}),
            writes=frozenset({out.buffer}),
            arg_values={"out": out, "inp": inp},
        )
    )


def test_fold_unary_neg_and_do_not_mutate_input_graph():
    graph = _new_graph()
    b_in = _buffer(graph, (4,))
    b_out = _buffer(graph, (4,))
    inp = _vr(b_in, (4,))
    out = _vr(b_out, (4,))
    _fill(graph, inp, 2.0)
    _map(graph, inp, out, OpId.NEG)

    new = ConstantFoldingPass().run(graph)

    assert graph.prims[-1].kind == "map"
    assert new.prims[-1].kind == "fill"
    assert new.prims[-1].attrs["value"] == -2.0
    assert new.prims[-1].outputs[0] == out


def test_fold_binary_zip():
    graph = _new_graph()
    a = _vr(_buffer(graph, ()), ())
    b = _vr(_buffer(graph, ()), ())
    out = _vr(_buffer(graph, ()), ())
    _fill(graph, a, 2.0)
    _fill(graph, b, 3.0)
    _zip(graph, a, b, out, OpId.MUL)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "fill"
    assert new.prims[-1].attrs["value"] == 6.0


def test_fold_broadcast_keeps_output_shape():
    graph = _new_graph()
    inp = _vr(_buffer(graph, ()), ())
    out = _vr(_buffer(graph, (2, 3)), (2, 3))
    _fill(graph, inp, 2.0)
    _broadcast(graph, inp, out)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "fill"
    assert new.prims[-1].outputs[0].shape == (2, 3)
    assert new.prims[-1].attrs["value"] == 2.0


def test_fixed_point():
    graph = _new_graph()
    a = _vr(_buffer(graph, (4,)), (4,))
    mid = _vr(_buffer(graph, (4,)), (4,))
    b = _vr(_buffer(graph, (4,)), (4,))
    out = _vr(_buffer(graph, (4,)), (4,))
    _fill(graph, a, 2.0)
    _map(graph, a, mid, OpId.NEG)
    _fill(graph, b, 3.0)
    _zip(graph, mid, b, out, OpId.MUL)

    p = ConstantFoldingPass()
    new = p.run(graph)
    assert new.prims[-1].kind == "fill"
    assert new.prims[-1].attrs["value"] == -6.0
    assert p.stats.rounds >= 2
    assert p.stats.folded_constants == 2


def test_skip_transcendental():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (4,)), (4,))
    out = _vr(_buffer(graph, (4,)), (4,))
    _fill(graph, inp, 2.0)
    _map(graph, inp, out, OpId.EXP)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "map"


def test_skip_param_input():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (4,), kind="param"), (4,))
    out = _vr(_buffer(graph, (4,)), (4,))
    _map(graph, inp, out, OpId.NEG)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "map"


def test_skip_div_by_zero():
    graph = _new_graph()
    a = _vr(_buffer(graph, ()), ())
    b = _vr(_buffer(graph, ()), ())
    out = _vr(_buffer(graph, ()), ())
    _fill(graph, a, 1.0)
    _fill(graph, b, 0.0)
    _zip(graph, a, b, out, OpId.DIV)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "zip"


def test_skip_non_workspace_output():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (4,)), (4,))
    out = _vr(_buffer(graph, (4,), kind="param"), (4,))
    _fill(graph, inp, 2.0)
    _map(graph, inp, out, OpId.NEG)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "map"


def test_skip_partial_fill():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (2,), nbytes=16), (2,))
    out = _vr(_buffer(graph, (2,)), (2,))
    _fill(graph, inp, 2.0)
    _map(graph, inp, out, OpId.NEG)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "map"


def test_fold_pow_scalar_one():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (4,)), (4,))
    out = _vr(_buffer(graph, (4,)), (4,))
    _fill(graph, inp, 2.0)
    _pow(graph, inp, out, 1.0)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "fill"
    assert new.prims[-1].attrs["value"] == 2.0


def test_skip_pow_scalar_not_one():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (4,)), (4,))
    out = _vr(_buffer(graph, (4,)), (4,))
    _fill(graph, inp, 2.0)
    _pow(graph, inp, out, 2.0)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "pow_scalar"


def test_output_buffer_can_fold():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (4,)), (4,))
    out = _vr(_buffer(graph, (4,), kind="output"), (4,))
    graph.outputs.append(out.buffer)
    _fill(graph, inp, 2.0)
    _map(graph, inp, out, OpId.NEG)

    new = ConstantFoldingPass().run(graph)
    assert new.prims[-1].kind == "fill"
    assert new.prims[-1].attrs["value"] == -2.0


def test_pass_manager_and_stats():
    graph = _new_graph()
    inp = _vr(_buffer(graph, (4,)), (4,))
    out = _vr(_buffer(graph, (4,)), (4,))
    _fill(graph, inp, 2.0)
    _map(graph, inp, out, OpId.NEG)

    manager = PassManager([ConstantFoldingPass()])
    new = manager.run(graph)
    assert new.prims[-1].kind == "fill"
    assert manager.stats[0].name == "constant_folding"
    assert manager.stats[0].folded_constants == 1


def test_real_s1_graph_smoke():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch, optimize=False)
    try:
        new = ConstantFoldingPass().run(step.graph)
        assert len(new.prims) == len(step.graph.prims)
        assert new.real_calls == step.graph.real_calls
    finally:
        step.close()
