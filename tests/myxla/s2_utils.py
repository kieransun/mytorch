"""S2 测试用的小型 Graph builder。"""

from __future__ import annotations

import math

from mytorch.core.shape import strides_from_shape
from mytorch.ops.op_id import OpId
from mytorch.myxla.ir import CONSTANT, ZERO_INIT, BufferMeta, Graph, Prim, ValueRef


def new_graph() -> Graph:
    return Graph(buffers={}, prims=[], device="cpu", dynamic_scalars={})


def add_buffer(graph: Graph, shape, *, kind: str = "workspace", nbytes=None) -> int:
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


def vr(bid: int, shape, *, offset: int = 0, strides=None) -> ValueRef:
    shape = tuple(shape)
    if strides is None:
        strides = strides_from_shape(shape)
    return ValueRef(
        buffer=bid,
        offset=int(offset),
        shape=shape,
        strides=tuple(strides),
        dtype="float32",
        device="cpu",
    )


def add_fill(graph: Graph, out: ValueRef, value: float) -> Prim:
    prim = Prim(
        id=len(graph.prims),
        kind="fill",
        outputs=(out,),
        attrs={"value": float(value)},
        writes=frozenset({out.buffer}),
        effects=frozenset({ZERO_INIT if value == 0 else CONSTANT}),
        arg_values={"out": out},
    )
    graph.prims.append(prim)
    return prim


def add_map(graph: Graph, inp: ValueRef, out: ValueRef, op: OpId) -> Prim:
    prim = Prim(
        id=len(graph.prims),
        kind="map",
        inputs=(inp,),
        outputs=(out,),
        attrs={"op_id": int(op)},
        reads=frozenset({inp.buffer}),
        writes=frozenset({out.buffer}),
        arg_values={"out": out, "inp": inp},
    )
    graph.prims.append(prim)
    return prim


def add_zip(
    graph: Graph, a: ValueRef, b: ValueRef, out: ValueRef, op: OpId
) -> Prim:
    prim = Prim(
        id=len(graph.prims),
        kind="zip",
        inputs=(a, b),
        outputs=(out,),
        attrs={"op_id": int(op)},
        reads=frozenset({a.buffer, b.buffer}),
        writes=frozenset({out.buffer}),
        arg_values={"out": out, "a": a, "b": b},
    )
    graph.prims.append(prim)
    return prim


def add_broadcast(graph: Graph, inp: ValueRef, out: ValueRef) -> Prim:
    prim = Prim(
        id=len(graph.prims),
        kind="broadcast_to",
        inputs=(inp,),
        outputs=(out,),
        reads=frozenset({inp.buffer}),
        writes=frozenset({out.buffer}),
        arg_values={"out": out, "inp": inp},
    )
    graph.prims.append(prim)
    return prim


def add_pow(graph: Graph, inp: ValueRef, out: ValueRef, scalar: float) -> Prim:
    prim = Prim(
        id=len(graph.prims),
        kind="pow_scalar",
        inputs=(inp,),
        outputs=(out,),
        attrs={"scalar": float(scalar)},
        reads=frozenset({inp.buffer}),
        writes=frozenset({out.buffer}),
        arg_values={"out": out, "inp": inp},
    )
    graph.prims.append(prim)
    return prim
