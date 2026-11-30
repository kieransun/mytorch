"""compile_train_step 默认接入 S2 四件套的端到端验证。"""

from __future__ import annotations

import numpy as np

from mytorch.myxla import compile_train_step
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model


def test_compile_train_step_runs_s2_by_default():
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

    optimized = compile_train_step(model, loss_fn, batch)
    raw = compile_train_step(model, loss_fn, batch, optimize=False)
    try:
        assert [p["name"] for p in optimized.pass_stats] == [
            "constant_folding",
            "identity_elimination",
            "cse",
            "dce",
        ]
        assert raw.pass_stats == []
        assert len(optimized.graph.prims) < len(raw.graph.prims)

        identity = next(
            p for p in optimized.pass_stats if p["name"] == "identity_elimination"
        )
        dce = next(p for p in optimized.pass_stats if p["name"] == "dce")
        assert identity["removed_identities"] >= 1
        assert dce["removed_prims"] >= 1
        assert optimized.stats().extra["passes"] == optimized.pass_stats
        assert optimized.explain()["passes"] == optimized.pass_stats

        optimized.load_batch(batch)
        replay_loss = float(optimized.step().item())
        assert np.allclose(replay_loss, eager_value, rtol=1e-6, atol=1e-6)
        for name, p in model.named_parameters():
            assert np.allclose(
                p.grad.to_numpy(), eager_grads[name], rtol=1e-5, atol=1e-6
            )
    finally:
        optimized.close()
        raw.close()


def test_optimize_false_skips_s2():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch, optimize=False)
    try:
        assert step.pass_stats == []
        assert step.stats().extra["passes"] == []
    finally:
        step.close()
