import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.ops.cuda import backend as cbe
from mytorch.ops.cuda.backend import cuda_available

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA backend is not available"
)

CUDA = Device.cuda(0)
CPU = Device.cpu()


def _cuda(x):
    return from_numpy(np.ascontiguousarray(x), device=CUDA)


@pytest.mark.parametrize("op", ["add", "mul", "sub", "div"])
def test_tail_broadcast_b_side(op):
    rng = np.random.RandomState(21)
    x_np = rng.randn(4, 5, 6).astype(np.float32)
    bias_np = rng.randn(6).astype(np.float32) + 2.0
    x = _cuda(x_np)
    bias = _cuda(bias_np)
    if op == "add":
        got = (x + bias).to_numpy(); ref = x_np + bias_np
    elif op == "mul":
        got = (x * bias).to_numpy(); ref = x_np * bias_np
    elif op == "sub":
        got = (x - bias).to_numpy(); ref = x_np - bias_np
    else:
        got = (x / bias).to_numpy(); ref = x_np / bias_np
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_tail_broadcast_a_side():
    rng = np.random.RandomState(22)
    x_np = rng.randn(4, 5, 6).astype(np.float32)
    bias_np = rng.randn(6).astype(np.float32)
    got = (_cuda(bias_np) + _cuda(x_np)).to_numpy()
    np.testing.assert_allclose(got, bias_np + x_np, rtol=1e-5, atol=1e-5)


def test_tail_broadcast_2d_suffix():
    rng = np.random.RandomState(23)
    x_np = rng.randn(4, 5, 6).astype(np.float32)
    pos_np = rng.randn(5, 6).astype(np.float32)
    got = (_cuda(x_np) + _cuda(pos_np)).to_numpy()
    np.testing.assert_allclose(got, x_np + pos_np, rtol=1e-5, atol=1e-5)


def test_tail_broadcast_1xC():
    rng = np.random.RandomState(24)
    x_np = rng.randn(4, 5, 6).astype(np.float32)
    bias_np = rng.randn(1, 6).astype(np.float32)
    got = (_cuda(x_np) + _cuda(bias_np)).to_numpy()
    np.testing.assert_allclose(got, x_np + bias_np, rtol=1e-5, atol=1e-5)


def test_leading_dim_broadcast_falls_back():
    rng = np.random.RandomState(25)
    a_np = rng.randn(4, 1).astype(np.float32)
    b_np = rng.randn(4, 5).astype(np.float32)
    got = (_cuda(a_np) + _cuda(b_np)).to_numpy()
    np.testing.assert_allclose(got, a_np + b_np, rtol=1e-5, atol=1e-5)


def test_non_contiguous_tail_falls_back():
    rng = np.random.RandomState(26)
    x_np = rng.randn(4, 5, 6).astype(np.float32)[..., ::2]
    bias_full = rng.randn(6).astype(np.float32)
    bias_view = from_numpy(bias_full, device=CUDA)[::2]
    assert not bias_view.is_contiguous()
    got = (_cuda(x_np) + bias_view).to_numpy()
    np.testing.assert_allclose(got, x_np + bias_full[::2], rtol=1e-5, atol=1e-5)


def _backward(device):
    rng = np.random.RandomState(27)
    x_np = rng.randn(4, 5, 6).astype(np.float32)
    bias_np = rng.randn(6).astype(np.float32)
    x = from_numpy(x_np.copy(), device=device, requires_grad=True)
    bias = from_numpy(bias_np.copy(), device=device, requires_grad=True)
    (x * bias).sum().backward()
    return x.grad.to_numpy(), bias.grad.to_numpy()


def test_tail_backward_cpu_cuda_parity():
    for c, g in zip(_backward(CPU), _backward(CUDA)):
        np.testing.assert_allclose(g, c, rtol=1e-4, atol=1e-4)


class _CountingExt:
    def __init__(self, real):
        self.real = real
        self.tail = 0
        self.strided = 0

    def __getattr__(self, name):
        fn = getattr(self.real, name)
        if name == "zip_tail":
            def wrapped(*args, **kwargs):
                self.tail += 1
                return fn(*args, **kwargs)
            return wrapped
        if name == "zip_strided":
            def wrapped(*args, **kwargs):
                self.strided += 1
                return fn(*args, **kwargs)
            return wrapped
        return fn


def test_dispatch_uses_tail_kernel(monkeypatch):
    proxy = _CountingExt(cbe._ext())
    monkeypatch.setattr(cbe, "_MODULE", proxy)
    rng = np.random.RandomState(28)
    x = _cuda(rng.randn(4, 5, 6).astype(np.float32))
    bias = _cuda(rng.randn(6).astype(np.float32))
    _ = x + bias
    assert proxy.tail == 1
    assert proxy.strided == 0


def test_dispatch_leading_dim_uses_strided(monkeypatch):
    proxy = _CountingExt(cbe._ext())
    monkeypatch.setattr(cbe, "_MODULE", proxy)
    rng = np.random.RandomState(29)
    a = _cuda(rng.randn(4, 1).astype(np.float32))
    b = _cuda(rng.randn(4, 5).astype(np.float32))
    _ = a + b
    assert proxy.tail == 0
    assert proxy.strided == 1
