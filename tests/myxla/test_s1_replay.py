"""S1-2：replay 数值、多步 grad slot 与 guard cache。"""

from __future__ import annotations

import numpy as np
import pytest

from mytorch.autograd.optim import SGD
from mytorch.nn import clip_grad_norm_
from mytorch.myxla import TrainStepCompiler, compile_train_step
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model


def _eager_step(model, batch, loss_fn):
    model.zero_grad()
    loss = loss_fn(model, batch)
    loss.backward()
    grads = {name: p.grad.to_numpy().copy() for name, p in model.named_parameters()}
    return float(loss.item()), grads


def test_replay_matches_eager_single_step():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()

    eager_loss, eager_grads = _eager_step(model, batch, loss_fn)
    model.zero_grad()

    step = compile_train_step(model, loss_fn, batch)
    step.load_batch(batch)
    replay_loss = float(step.step().item())

    assert np.allclose(replay_loss, eager_loss, rtol=1e-6, atol=1e-6)
    for name, p in model.named_parameters():
        assert np.allclose(p.grad.to_numpy(), eager_grads[name], rtol=1e-5, atol=1e-6)
    step.close()


def test_multi_step_matches_eager():
    model_eager = make_model(seed=123)
    model_compiled = make_model(seed=123)
    batch = make_batch()
    loss_fn = make_loss_fn()
    opt_eager = SGD(model_eager.parameters(), lr=0.05)
    opt_compiled = SGD(model_compiled.parameters(), lr=0.05)
    step = compile_train_step(model_compiled, loss_fn, batch)

    for _ in range(3):
        model_eager.zero_grad()
        loss_eager = loss_fn(model_eager, batch)
        loss_eager.backward()
        opt_eager.step()

        step.load_batch(batch)
        loss_compiled = step.step()
        opt_compiled.step()

        assert np.allclose(
            float(loss_compiled.item()), float(loss_eager.item()), rtol=1e-6, atol=1e-6
        )
        for pe, pc in zip(model_eager.parameters(), model_compiled.parameters()):
            assert np.allclose(pe.to_numpy(), pc.to_numpy(), rtol=1e-6, atol=1e-6)
    step.close()


def test_grad_slot_rebinds_after_clip_replaces_pgrad():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch)

    step.load_batch(batch)
    step.step()
    # 强制 clip 走缩放分支，替换 p.grad 对象
    clip_grad_norm_(model.parameters(), max_norm=1e-8, eps=1e-12)
    assert all(p.grad is not None for p in model.parameters())

    eager_loss, eager_grads = _eager_step(model, batch, loss_fn)
    model.zero_grad()
    step.load_batch(batch)
    replay_loss = float(step.step().item())

    assert np.allclose(replay_loss, eager_loss, rtol=1e-6, atol=1e-6)
    for name, p in model.named_parameters():
        assert np.allclose(p.grad.to_numpy(), eager_grads[name], rtol=1e-5, atol=1e-6)
    step.close()


def test_guard_key_changes_on_requires_grad():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    compiler = TrainStepCompiler(mode="replay", cache_size_limit=2)
    first = compiler.compile(model, loss_fn, batch)

    param = next(model.parameters())
    param.requires_grad_(False)
    try:
        second = compiler.compile(model, loss_fn, batch)
        assert second is not first
    finally:
        param.requires_grad_(True)
    compiler.close()


def test_guard_cache_reuses_same_key():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    compiler = TrainStepCompiler(mode="replay", cache_size_limit=2)

    first = compiler.compile(model, loss_fn, batch)
    second = compiler.compile(model, loss_fn, batch)
    assert first is second
    assert compiler.stats()["cache_hits"] == 1

    other = compiler.compile(model, loss_fn, make_batch(b=3))
    assert other is not first
    assert compiler.stats()["cache_size"] == 2
    compiler.close()


def test_load_batch_shape_mismatch_raises():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch)
    with pytest.raises(ValueError):
        step.load_batch(make_batch(b=3))
    step.close()


def test_eager_mode():
    model = make_model()
    batch = make_batch()
    loss_fn = make_loss_fn()
    step = compile_train_step(model, loss_fn, batch, mode="eager")
    step.load_batch(batch)
    loss = step.step()
    assert np.isfinite(float(loss.item()))
    assert step.stats().mode == "eager"
    step.close()


def test_eager_mode_accepts_host_batch():
    model = make_model()
    loss_fn = make_loss_fn()
    host = tuple(t.to_numpy() for t in make_batch())
    step = compile_train_step(model, loss_fn, host, mode="eager")
    step.load_batch(host)
    loss = step.step()
    assert np.isfinite(float(loss.item()))
    step.close()
