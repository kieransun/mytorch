"""S3-3：device seed ABI、dropout fw/bw slot 绑定与真实 dropout 图。"""

from __future__ import annotations

import numpy as np
import pytest

from mytorch.core.device import Device
from mytorch.ops.dispatch import get_backend
from mytorch.tensor import empty, from_numpy
from mytorch.myxla import (
    DynamicScalar,
    Prim,
    build_seed_slots,
    compile_train_step,
)
from mytorch.myxla.signatures import PRIM_SIGNATURES
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import new_graph


def test_dropout_signature_declares_optional_seed_ptr():
    for kind in ("dropout_fw", "dropout_bw"):
        sig = PRIM_SIGNATURES[kind]
        assert sig.params[-1] == "seed_ptr"
        assert "seed_ptr" in sig.optional


def test_cpu_dropout_accepts_host_seed_and_rejects_device_seed():
    backend = get_backend(Device.cpu())
    x = from_numpy(np.arange(1, 9, dtype=np.float32))
    out = empty(x.shape)

    backend.dropout_fw(out._impl, x._impl, 0.5, 123, 0)
    values = out.to_numpy()
    assert np.all((values == 0.0) | np.isclose(values, x.to_numpy() * 2.0))

    with pytest.raises(ValueError, match="device seed"):
        backend.dropout_fw(out._impl, x._impl, 0.5, 123, 4096)
    with pytest.raises(ValueError, match="device seed"):
        backend.dropout_bw(out._impl, x._impl, 0.5, 123, 4096)


def test_seed_slots_pair_fw_and_bw_by_dynamic_scalar():
    graph = new_graph()
    a = DynamicScalar(name="dropout_seed:0", dtype="int32", value=1)
    b = DynamicScalar(name="dropout_seed:1", dtype="int32", value=2)
    graph.dynamic_scalars = {a.name: a, b.name: b}
    graph.prims = [
        Prim(id=0, kind="dropout_fw", dynamic={"seed": a}),
        Prim(id=1, kind="dropout_fw", dynamic={"seed": b}),
        Prim(id=2, kind="dropout_bw", dynamic={"seed": a}),
        Prim(id=3, kind="dropout_bw", dynamic={"seed": b}),
    ]

    slots = build_seed_slots(graph)
    assert slots[0] == slots[2]
    assert slots[1] == slots[3]
    assert slots[0] != slots[1]
    assert len(set(slots.values())) == 2


def test_seed_slots_ignore_non_dropout_prims():
    graph = new_graph()
    graph.prims = [Prim(id=0, kind="map")]
    assert build_seed_slots(graph) == {}


def test_real_dropout_graph_pairs_fw_bw_slots():
    step = compile_train_step(
        make_model(dropout=0.1), make_loss_fn(), make_batch()
    )
    try:
        slots = build_seed_slots(step.graph)
        fw = [p for p in step.graph.prims if p.kind == "dropout_fw"]
        bw = [p for p in step.graph.prims if p.kind == "dropout_bw"]
        assert fw and len(fw) == len(bw)

        fw_by_dynamic = {id(p.dynamic["seed"]): p.id for p in fw}
        for prim in bw:
            paired = fw_by_dynamic[id(prim.dynamic["seed"])]
            assert slots[prim.id] == slots[paired]
        assert len(set(slots.values())) == len(fw)
    finally:
        step.close()


def test_replay_passes_zero_seed_ptr_and_uses_host_seed():
    step = compile_train_step(
        make_model(dropout=0.1), make_loss_fn(), make_batch()
    )
    try:
        prim = next(p for p in step.graph.prims if p.kind == "dropout_fw")
        args = step._build_args(prim)
        assert args[-1] == 0
        assert step.explain()["seed_slots"] == 0
        step.load_batch(make_batch())
        step.step()
        assert step.stats().allocs_in_replay == 0
    finally:
        step.close()
