"""S1-1：捕获完整性与 IR 结构。"""

from __future__ import annotations

import numpy as np

from mytorch.myxla import compile_train_step, pad_examples
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model


def test_capture_completeness_and_ir_shape():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch)
    graph = step.graph

    assert graph.real_calls == graph.recorded_calls > 0
    kinds = [p.kind for p in graph.prims]
    for kind in (
        "layernorm_fw",
        "layernorm_bw",
        "cross_entropy_fw",
        "cross_entropy_bw",
        "scatter_add",
        "matmul",
    ):
        assert kind in kinds, f"missing {kind}"

    ln_fw = [p for p in graph.prims if p.kind == "layernorm_fw"]
    ln_bw = [p for p in graph.prims if p.kind == "layernorm_bw"]
    assert ln_fw and all(len(p.outputs) == 3 for p in ln_fw)
    assert ln_bw and all(len(p.inouts) == 2 for p in ln_bw)
    assert graph.saved
    assert any(p.kind == "fill" for p in graph.prims)
    assert any("atomic_accum" in p.effects for p in graph.prims)
    assert all(meta.trace_storage is None for meta in graph.buffers.values())
    text = step.dump_ir()
    assert "layernorm_fw" in text and "cross_entropy_fw" in text
    step.close()


def test_dropout_dynamic_seed_pairing():
    model = make_model(dropout=0.1)
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch)
    graph = step.graph

    fw = [p for p in graph.prims if p.kind == "dropout_fw"]
    bw = [p for p in graph.prims if p.kind == "dropout_bw"]
    assert len(fw) == len(bw) > 0
    assert {id(p.dynamic["seed"]) for p in fw} == {
        id(p.dynamic["seed"]) for p in bw
    }

    step.load_batch(batch)
    losses = [float(step.step().item()) for _ in range(2)]
    assert all(np.isfinite(losses))
    assert losses[0] != losses[1]
    step.close()


def test_pad_examples():
    arr = np.zeros((2, 2, 5), dtype=np.int32)
    arr[:, 0, :] = 3
    arr[:, 1, 2:] = 1
    out = pad_examples(arr, 4, pad_id=0)
    assert out.shape == (4, 2, 5)
    assert np.array_equal(out[:2], arr)
    assert np.all(out[2:, 0, :] == 0)
    assert np.all(out[2:, 1, :] == 0)
