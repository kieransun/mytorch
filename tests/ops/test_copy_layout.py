import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.ops.cuda import backend as cbe
from mytorch.ops.cuda.backend import cuda_available

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA backend is not available"
)

CUDA = Device.cuda(0)
B, H, T, Dh = 2, 2, 3, 4
C = H * Dh


def _t(x):
    return from_numpy(np.ascontiguousarray(x), device=CUDA)


def test_split_forward_head_layout():
    rng = np.random.RandomState(51)
    x_np = rng.randn(B, T, C).astype(np.float32)
    p = _t(x_np).reshape(B, T, H, Dh).permute(0, 2, 1, 3)
    np.testing.assert_allclose(
        p.contiguous().to_numpy(),
        x_np.reshape(B, T, H, Dh).transpose(0, 2, 1, 3),
        rtol=1e-6,
        atol=1e-6,
    )


def test_split_backward_head_layout():
    rng = np.random.RandomState(52)
    g_np = rng.randn(B, H, T, Dh).astype(np.float32)
    p = _t(g_np).permute(0, 2, 1, 3)
    np.testing.assert_allclose(
        p.contiguous().to_numpy(), g_np.transpose(0, 2, 1, 3), rtol=1e-6, atol=1e-6
    )


def test_merge_forward_head_layout():
    rng = np.random.RandomState(53)
    y_np = rng.randn(B * H, T, Dh).astype(np.float32)
    p = _t(y_np).reshape(B, H, T, Dh).permute(0, 2, 1, 3)
    np.testing.assert_allclose(
        p.contiguous().to_numpy(),
        y_np.reshape(B, H, T, Dh).transpose(0, 2, 1, 3),
        rtol=1e-6,
        atol=1e-6,
    )


def test_merge_backward_head_layout():
    rng = np.random.RandomState(54)
    g_np = rng.randn(B, T, H, Dh).astype(np.float32)
    p = _t(g_np).permute(0, 2, 1, 3)
    np.testing.assert_allclose(
        p.contiguous().to_numpy(), g_np.transpose(0, 2, 1, 3), rtol=1e-6, atol=1e-6
    )


def test_3d_transpose_layout():
    rng = np.random.RandomState(55)
    o, r, c = 4, 3, 4
    src_np = rng.randn(o, c, r).astype(np.float32)
    p = _t(src_np).permute(0, 2, 1)
    np.testing.assert_allclose(
        p.contiguous().to_numpy(), src_np.transpose(0, 2, 1), rtol=1e-6, atol=1e-6
    )


def test_arbitrary_permute_falls_back():
    rng = np.random.RandomState(56)
    src_np = rng.randn(B, H, T, Dh).astype(np.float32)
    p = _t(src_np).permute(0, 1, 3, 2)
    np.testing.assert_allclose(
        p.contiguous().to_numpy(), src_np.transpose(0, 1, 3, 2), rtol=1e-6, atol=1e-6
    )


class _CountingExt:
    def __init__(self, real):
        self.real = real
        self.counts = {}

    def __getattr__(self, name):
        fn = getattr(self.real, name)
        if name in ("copy_head", "copy_transpose3d", "map_strided"):
            def wrapped(*args, **kwargs):
                self.counts[name] = self.counts.get(name, 0) + 1
                return fn(*args, **kwargs)
            return wrapped
        return fn


def test_dispatch_head_and_transpose(monkeypatch):
    rng = np.random.RandomState(57)
    x = _t(rng.randn(B, T, C).astype(np.float32))
    src = _t(rng.randn(4, 4, 3).astype(np.float32))
    proxy = _CountingExt(cbe._ext())
    monkeypatch.setattr(cbe, "_MODULE", proxy)

    x.reshape(B, T, H, Dh).permute(0, 2, 1, 3).contiguous()
    assert proxy.counts.get("copy_head") == 1
    assert proxy.counts.get("map_strided", 0) == 0

    proxy.counts.clear()
    src.permute(0, 2, 1).contiguous()
    assert proxy.counts.get("copy_transpose3d") == 1
    assert proxy.counts.get("map_strided", 0) == 0


def test_dispatch_fallback(monkeypatch):
    rng = np.random.RandomState(58)
    src = _t(rng.randn(B, H, T, Dh).astype(np.float32))
    proxy = _CountingExt(cbe._ext())
    monkeypatch.setattr(cbe, "_MODULE", proxy)
    src.permute(0, 1, 3, 2).contiguous()
    assert proxy.counts.get("copy_head", 0) == 0
    assert proxy.counts.get("copy_transpose3d", 0) == 0
    assert proxy.counts.get("map_strided") == 1
