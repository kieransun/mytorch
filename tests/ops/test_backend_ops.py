import numpy as np
import pytest

from mytorch import Device, from_numpy, zeros
from mytorch.ops.cuda.backend import cuda_available

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA backend is not available"
)

CPU = Device.cpu()
CUDA = Device.cuda(0)
rng = np.random.RandomState(11)


def test_reduce_all_dims():
    x_np = rng.randn(4, 5, 6).astype(np.float32)
    x = from_numpy(x_np, device=CUDA)
    for dim in (0, 1, 2):
        np.testing.assert_allclose(x.sum(dim).to_numpy(), x_np.sum(axis=dim), rtol=1e-5)
        np.testing.assert_allclose(
            x.sum(dim, keepdim=True).to_numpy(),
            x_np.sum(axis=dim, keepdims=True),
            rtol=1e-5,
        )
    assert x.sum().shape == ()
    np.testing.assert_allclose(x.sum().to_numpy(), x_np.sum(), rtol=1e-5)


def test_reduce_large_full():
    big = rng.randn(1000, 1000).astype(np.float32)
    t = from_numpy(big, device=CUDA)
    np.testing.assert_allclose(t.sum().to_numpy(), big.sum(), rtol=1e-4)


def test_reduce_on_non_contiguous_view():
    x_np = rng.randn(4, 5, 6).astype(np.float32)
    x = from_numpy(x_np, device=CUDA)
    p = x.permute(2, 0, 1)
    np.testing.assert_allclose(
        p.sum(1).to_numpy(), x_np.transpose(2, 0, 1).sum(1), rtol=1e-5
    )
    np.testing.assert_allclose(
        p.sum(0).to_numpy(), x_np.transpose(2, 0, 1).sum(0), rtol=1e-5
    )


def test_matmul_shapes():
    for m, k, n in [(7, 9, 11), (32, 32, 32), (1, 5, 1), (64, 1, 64), (100, 17, 3)]:
        a_np = rng.randn(m, k).astype(np.float32)
        b_np = rng.randn(k, n).astype(np.float32)
        a = from_numpy(a_np, device=CUDA)
        b = from_numpy(b_np, device=CUDA)
        np.testing.assert_allclose(
            (a @ b).to_numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4
        )


def test_matmul_batched_3d():
    a_np = rng.randn(2, 4, 5).astype(np.float32)
    b_np = rng.randn(2, 5, 6).astype(np.float32)
    out = from_numpy(a_np, device=CUDA) @ from_numpy(b_np, device=CUDA)
    np.testing.assert_allclose(out.to_numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4)


def test_matmul_accepts_non_contiguous_inputs():
    a_np = rng.randn(6, 4).astype(np.float32)
    a = from_numpy(a_np, device=CUDA).permute(1, 0)
    np.testing.assert_allclose(
        (a @ a.permute(1, 0)).to_numpy(),
        a_np.T @ a_np,
        rtol=1e-4,
        atol=1e-4,
    )


def test_pow_scalar():
    x_np = rng.randn(10).astype(np.float32)
    x = from_numpy(x_np, device=CUDA, requires_grad=True)
    y = x**3
    np.testing.assert_allclose(y.to_numpy(), x_np**3, rtol=1e-4)
    y.backward(from_numpy(np.ones(10, np.float32), device=CUDA))
    np.testing.assert_allclose(x.grad.to_numpy(), 3 * x_np**2, rtol=1e-4, atol=1e-3)


def test_broadcast_to_matches_cpu():
    target = (3, 4)
    for src_shape in [(4,), (3, 1), (1, 4), ()]:
        src_np = np.asarray(rng.randn(*src_shape), dtype=np.float32)
        cpu = from_numpy(src_np)._broadcast_to(target)
        gpu = from_numpy(src_np, device=CUDA)._broadcast_to(target)
        np.testing.assert_allclose(gpu.to_numpy(), cpu.to_numpy(), rtol=1e-6)


def test_reduce_backward_through_broadcast():
    a_np = rng.randn(3, 4).astype(np.float32)
    v_np = rng.randn(4).astype(np.float32)
    a = from_numpy(a_np, device=CUDA, requires_grad=True)
    v = from_numpy(v_np, device=CUDA, requires_grad=True)
    (a + v).sum(0).sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), np.ones((3, 4)))
    np.testing.assert_allclose(v.grad.to_numpy(), np.full(4, 3.0))

import numpy as np

from mytorch import Device, from_numpy
from mytorch.ops.cuda.backend import cuda_available

GPU = Device.cuda(0)


def test_reduce_dim0_grad_with_large_batch():
    """3D@2D 的反向是 (a^T @ grad).sum(0)，reduce_len = batch。

    batch >= 32 会跨过 reduce 内核的经验阈值（曾因此退化 4 倍），这里固定形状防止回归。
    """
    rng = np.random.RandomState(21)
    a_np = rng.randn(40, 4, 5).astype(np.float32)
    b_np = rng.randn(5, 6).astype(np.float32)
    a = from_numpy(a_np, device=GPU, requires_grad=True)
    b = from_numpy(b_np, device=GPU, requires_grad=True)

    (a @ b).sum().backward()

    g = np.ones((40, 4, 6), dtype=np.float32)
    np.testing.assert_allclose(a.grad.to_numpy(), g @ b_np.T, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        b.grad.to_numpy(), a_np.reshape(-1, 5).T @ g.reshape(-1, 6), rtol=1e-4, atol=1e-4
    )
