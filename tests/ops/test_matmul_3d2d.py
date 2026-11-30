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


def _run(device, a_np, w_np):
    a = from_numpy(a_np.copy(), device=device, requires_grad=True)
    w = from_numpy(w_np.copy(), device=device, requires_grad=True)
    out = a @ w
    out.sum().backward()
    return out.to_numpy(), a.grad.to_numpy(), w.grad.to_numpy()


@pytest.mark.parametrize(
    "shape", [(2, 3, 4, 5), (1, 3, 4, 5), (2, 1, 4, 5), (2, 3, 4, 1), (1, 1, 1, 1)]
)
def test_3d2d_forward_backward(shape):
    b, m, k, n = shape
    rng = np.random.RandomState(41)
    a_np = rng.randn(b, m, k).astype(np.float32)
    w_np = rng.randn(k, n).astype(np.float32)

    ref_out = a_np @ w_np
    ref_ga = np.ones((b, m, n), np.float32) @ w_np.T
    ref_gw = np.tensordot(a_np, np.ones((b, m, n), np.float32), axes=([0, 1], [0, 1]))

    out, ga, gw = _run(CUDA, a_np, w_np)
    np.testing.assert_allclose(out, ref_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ga, ref_ga, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gw, ref_gw, rtol=1e-4, atol=1e-4)

    if cuda_available():
        cpu = _run(CPU, a_np, w_np)
        for g, c in zip((out, ga, gw), cpu):
            np.testing.assert_allclose(g, c, rtol=1e-4, atol=1e-4)


def test_3d2d_non_contiguous_a_falls_back():
    rng = np.random.RandomState(42)
    physical = rng.randn(3, 5, 4).astype(np.float32)  # (B, K, M)
    logical = np.transpose(physical, (0, 2, 1))       # (B, M, K)
    w_np = rng.randn(5, 6).astype(np.float32)
    base = from_numpy(physical.copy(), device=CUDA, requires_grad=True)
    w = from_numpy(w_np.copy(), device=CUDA, requires_grad=True)
    a = base.permute(0, 2, 1)
    assert not a.is_contiguous()
    (a @ w).sum().backward()
    np.testing.assert_allclose(
        base.grad.to_numpy(),
        np.transpose(np.ones((3, 4, 6), np.float32) @ w_np.T, (0, 2, 1)),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        w.grad.to_numpy(),
        np.tensordot(logical, np.ones((3, 4, 6), np.float32), axes=([0, 1], [0, 1])),
        rtol=1e-4,
        atol=1e-4,
    )


def _reduce_count(monkeypatch):
    original = cbe.CudaBackend.reduce
    count = [0]

    def wrapped(self, *args, **kwargs):
        count[0] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cbe.CudaBackend, "reduce", wrapped)
    return count


def test_3d2d_has_no_sum_backward(monkeypatch):
    count = _reduce_count(monkeypatch)
    rng = np.random.RandomState(43)
    a = from_numpy(rng.randn(4, 5, 6).astype(np.float32), device=CUDA, requires_grad=True)
    w = from_numpy(rng.randn(6, 7).astype(np.float32), device=CUDA, requires_grad=True)
    out = a @ w
    out.backward(from_numpy(np.ones(out.shape, np.float32), device=CUDA))
    assert count[0] == 0


def test_3d2d_non_contiguous_still_uses_sum(monkeypatch):
    count = _reduce_count(monkeypatch)
    rng = np.random.RandomState(44)
    physical = rng.randn(4, 6, 5).astype(np.float32)
    base = from_numpy(physical.copy(), device=CUDA, requires_grad=True)
    a = base.permute(0, 2, 1)  # (4,5,6), non-contiguous
    w = from_numpy(rng.randn(6, 7).astype(np.float32), device=CUDA, requires_grad=True)
    out = a @ w
    out.backward(from_numpy(np.ones(out.shape, np.float32), device=CUDA))
    assert count[0] >= 1
