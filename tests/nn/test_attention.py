import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.nn import MultiHeadAttention, Parameter

CPU = Device.cpu()
DEVICES = [CPU]
try:
    from mytorch.ops.cuda.backend import cuda_available

    if cuda_available():
        DEVICES.append(Device.cuda(0))
except Exception:  # pragma: no cover
    pass

rng = np.random.RandomState(3)


def _build(device, d_model, heads, seed=0):
    r = np.random.RandomState(seed)
    attn = MultiHeadAttention(d_model, heads, dropout=0.0, causal=True, device=device)
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        lin = getattr(attn, name)
        w = (r.randn(d_model, d_model) * 0.3).astype(np.float32)
        b = (r.randn(d_model) * 0.1).astype(np.float32)
        setattr(attn, name, _with_params(lin, w, b, device))
    attn.eval()
    return attn


def _with_params(lin, w, b, device):
    from mytorch.nn import Linear

    new = Linear(w.shape[0], w.shape[1], device=device)
    new.weight = Parameter(from_numpy(w, device=device))
    new.bias = Parameter(from_numpy(b, device=device))
    return new


@pytest.mark.parametrize("device", DEVICES)
def test_attention_matches_reference(device):
    b, t, c, heads = 2, 4, 8, 2
    hd = c // heads
    x_np = rng.randn(b, t, c).astype(np.float32)
    attn = _build(device, c, heads)

    x = from_numpy(x_np, device=device, requires_grad=True)
    y = attn(x)

    def proj(t_in, lin):
        return t_in @ lin.weight.to_numpy() + lin.bias.to_numpy()

    q, k, v = proj(x_np, attn.q_proj), proj(x_np, attn.k_proj), proj(x_np, attn.v_proj)

    def split(t_in):
        return t_in.reshape(b, t, heads, hd).transpose(0, 2, 1, 3).reshape(b * heads, t, hd)

    scores = split(q) @ split(k).transpose(0, 2, 1) / np.sqrt(hd)
    mask = np.tril(np.ones((t, t), dtype=bool))
    scores = np.where(mask, scores, -np.inf)
    e = np.exp(scores - scores.max(-1, keepdims=True))
    probs = e / e.sum(-1, keepdims=True)
    merged = (probs @ split(v)).reshape(b, heads, t, hd).transpose(0, 2, 1, 3).reshape(b, t, c)
    expected = proj(merged, attn.out_proj)

    np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-4, atol=1e-4)

    g = rng.randn(*y.shape).astype(np.float32)
    y.backward(from_numpy(g, device=device))
    assert np.isfinite(x.grad.to_numpy()).all()
    assert all(np.isfinite(p.grad.to_numpy()).all() for p in attn.parameters())


@pytest.mark.parametrize("device", DEVICES)
def test_causal_mask_blocks_future(device):
    b, t, c, heads = 1, 5, 8, 2
    x_np = rng.randn(b, t, c).astype(np.float32)
    attn = _build(device, c, heads, seed=7)

    base = attn(from_numpy(x_np, device=device)).to_numpy()

    changed = x_np.copy()
    changed[:, 3:, :] += 5.0  # 只改未来位置
    after = attn(from_numpy(changed, device=device)).to_numpy()

    # 位置 0..2 不能看到 3..4
    np.testing.assert_allclose(after[:, :3, :], base[:, :3, :], rtol=1e-5, atol=1e-5)
    assert not np.allclose(after[:, 3:, :], base[:, 3:, :])


@pytest.mark.parametrize("device", DEVICES)
def test_attention_gradients_finite(device):
    attn = _build(device, 8, 2, seed=11)
    attn.train()
    x = from_numpy(rng.randn(2, 4, 8).astype(np.float32), device=device, requires_grad=True)
    attn(x).backward(from_numpy(np.ones((2, 4, 8), np.float32), device=device))
    for p in attn.parameters():
        assert np.isfinite(p.grad.to_numpy()).all()