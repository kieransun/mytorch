import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.nn import CrossEntropy, Dropout, Embedding, LayerNorm, Linear, Parameter

CPU = Device.cpu()
DEVICES = [CPU]
try:
    from mytorch.ops.cuda.backend import cuda_available

    if cuda_available():
        DEVICES.append(Device.cuda(0))
except Exception:  # pragma: no cover
    pass

rng = np.random.RandomState(2)


@pytest.mark.parametrize("device", DEVICES)
def test_linear(device):
    w = (rng.randn(5, 3) * 0.2).astype(np.float32)
    b = (rng.randn(3) * 0.1).astype(np.float32)
    x_np = rng.randn(4, 5).astype(np.float32)

    layer = Linear(5, 3, device=device)
    layer.weight = Parameter(from_numpy(w, device=device))
    layer.bias = Parameter(from_numpy(b, device=device))

    x = from_numpy(x_np, device=device, requires_grad=True)
    y = layer(x)
    np.testing.assert_allclose(y.to_numpy(), x_np @ w + b, rtol=1e-5, atol=1e-5)

    g = rng.randn(4, 3).astype(np.float32)
    y.backward(from_numpy(g, device=device))
    np.testing.assert_allclose(layer.weight.grad.to_numpy(), x_np.T @ g, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(layer.bias.grad.to_numpy(), g.sum(0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_embedding_gather_and_scatter(device):
    vocab, dim = 7, 4
    w = rng.randn(vocab, dim).astype(np.float32)
    ids_np = np.array([[0, 3, 6], [2, 2, 1]], dtype=np.float32)

    emb = Embedding(vocab, dim, device=device)
    emb.weight = Parameter(from_numpy(w, device=device))
    ids = from_numpy(ids_np, device=device)
    out = emb(ids)
    np.testing.assert_allclose(out.to_numpy(), w[ids_np.astype(int)])

    g = rng.randn(*out.shape).astype(np.float32)
    out.backward(from_numpy(g, device=device))
    expected = np.zeros_like(w)
    np.add.at(expected, ids_np.astype(int).reshape(-1), g.reshape(-1, dim))
    np.testing.assert_allclose(emb.weight.grad.to_numpy(), expected, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_layer_norm_matches_reference(device):
    x_np = rng.randn(3, 5, 8).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, 8).astype(np.float32)
    beta = rng.uniform(-0.5, 0.5, 8).astype(np.float32)

    ln = LayerNorm(8, device=device)
    ln.weight = Parameter(from_numpy(gamma, device=device))
    ln.bias = Parameter(from_numpy(beta, device=device))

    x = from_numpy(x_np, device=device, requires_grad=True)
    y = ln(x)

    rows, d = 15, 8
    xf = x_np.reshape(rows, d)
    mean = xf.mean(1, keepdims=True)
    var = xf.var(1, keepdims=True)
    expected = ((xf - mean) / np.sqrt(var + 1e-5) * gamma + beta).reshape(x_np.shape)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-4, atol=1e-5)

    g = rng.randn(*x_np.shape).astype(np.float32)
    y.backward(from_numpy(g, device=device))

    rstd = 1.0 / np.sqrt(var + 1e-5)
    xhat = (xf - mean) * rstd
    gf = g.reshape(rows, d)
    gy = gf * gamma
    dx = (rstd * (gy - gy.mean(1, keepdims=True) - xhat * (gy * xhat).mean(1, keepdims=True))).reshape(x_np.shape)
    np.testing.assert_allclose(x.grad.to_numpy(), dx, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ln.weight.grad.to_numpy(), (gf * xhat).sum(0), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ln.bias.grad.to_numpy(), gf.sum(0), rtol=1e-4, atol=1e-3)


def test_dropout_eval_is_identity():
    d = Dropout(0.5).eval()
    x = from_numpy(np.ones(64, np.float32))
    assert d(x) is x


def test_dropout_train_masks_and_scales():
    d = Dropout(0.5).train()
    x = from_numpy(np.ones(20000, np.float32), requires_grad=True)
    y = d(x)
    arr = y.to_numpy()
    zero_ratio = float((arr == 0).mean())
    assert 0.45 < zero_ratio < 0.55
    np.testing.assert_allclose(arr[arr != 0], 2.0, rtol=1e-6)

    y.backward(from_numpy(np.ones_like(arr)))
    np.testing.assert_allclose(x.grad.to_numpy(), arr)


@pytest.mark.parametrize("device", DEVICES)
def test_cross_entropy(device):
    logits_np = rng.randn(6, 5).astype(np.float32)
    target_np = np.array([0, 4, 2, 2, 1, 3], dtype=np.float32)

    logits = from_numpy(logits_np, device=device, requires_grad=True)
    loss = CrossEntropy()(logits, from_numpy(target_np, device=device))

    x = logits_np - logits_np.max(1, keepdims=True)
    lse = np.log(np.exp(x).sum(1))
    expected = float(np.mean(lse - x[np.arange(6), target_np.astype(int)]))
    assert abs(loss.item() - expected) < 1e-5
    assert loss.shape == ()

    loss.backward()
    p = np.exp(x) / np.exp(x).sum(1, keepdims=True)
    p[np.arange(6), target_np.astype(int)] -= 1.0
    np.testing.assert_allclose(
        logits.grad.to_numpy(), p / 6.0, rtol=1e-5, atol=1e-7
    )


def test_cross_entropy_scales_with_upstream_grad():
    logits_np = rng.randn(3, 4).astype(np.float32)
    target = np.array([1, 2, 0], dtype=np.float32)

    def run(scale):
        logits = from_numpy(logits_np, requires_grad=True)
        loss = CrossEntropy()(logits, from_numpy(target))
        (loss * scale).backward()
        return logits.grad.to_numpy()

    np.testing.assert_allclose(run(2.0), 2.0 * run(1.0), rtol=1e-6, atol=1e-7)
import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.nn import CrossEntropy

CPU = Device.cpu()
DEVICES = [CPU]
try:
    from mytorch.ops.cuda.backend import cuda_available

    if cuda_available():
        DEVICES.append(Device.cuda(0))
except Exception:  # pragma: no cover
    pass

rng = np.random.RandomState(31)


@pytest.mark.parametrize("device", DEVICES)
def test_cross_entropy_with_row_weights(device):
    n, v = 12, 7
    logits_np = rng.randn(n, v).astype(np.float32)
    target_np = rng.randint(0, v, n).astype(np.float32)
    weights_np = rng.randint(0, 2, n).astype(np.float32)
    weights_np[:3] = 0.0  # 保证有被屏蔽的行

    logits = from_numpy(logits_np, device=device, requires_grad=True)
    loss = CrossEntropy()(
        logits,
        from_numpy(target_np, device=device),
        from_numpy(weights_np, device=device),
    )

    x = logits_np - logits_np.max(1, keepdims=True)
    lse = np.log(np.exp(x).sum(1))
    per_row = lse - x[np.arange(n), target_np.astype(int)]
    expected = float((per_row * weights_np).sum() / weights_np.sum())
    assert abs(loss.item() - expected) < 1e-5

    loss.backward()
    p = np.exp(x) / np.exp(x).sum(1, keepdims=True)
    p[np.arange(n), target_np.astype(int)] -= 1.0
    expected_grad = p * (weights_np / weights_np.sum())[:, None]
    np.testing.assert_allclose(
        logits.grad.to_numpy(), expected_grad, rtol=1e-5, atol=1e-7
    )
    # 被屏蔽的行（source 侧）不应有任何梯度
    np.testing.assert_array_equal(logits.grad.to_numpy()[weights_np == 0], 0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_cross_entropy_all_zero_weights_is_finite(device):
    n, v = 4, 5
    logits = from_numpy(rng.randn(n, v).astype(np.float32), device=device, requires_grad=True)
    loss = CrossEntropy()(
        logits,
        from_numpy(np.zeros(n, np.float32), device=device),
        from_numpy(np.zeros(n, np.float32), device=device),
    )
    loss.backward()
    assert np.isfinite(loss.item())
    assert np.isfinite(logits.grad.to_numpy()).all()


def test_cross_entropy_weight_numel_mismatch():
    logits = from_numpy(np.zeros((3, 4), np.float32))
    with pytest.raises(ValueError, match="weights numel"):
        CrossEntropy()(logits, from_numpy(np.zeros(3, np.float32)), from_numpy(np.zeros(2, np.float32)))

