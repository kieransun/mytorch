import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.ops.cuda.backend import cuda_available
from mytorch.ops.matmul_layout import dense_matmul_kind

CPU = Device.cpu()
CUDA = Device.cuda(0)
DEVICES = [CPU] + ([CUDA] if cuda_available() else [])


def _logical(a_np, trans, device):
    if trans:
        phys = np.ascontiguousarray(a_np.T)
        return from_numpy(phys, device=device).permute(1, 0)
    return from_numpy(np.ascontiguousarray(a_np), device=device)


def _logical3(a_np, trans, device):
    if trans:
        phys = np.ascontiguousarray(np.transpose(a_np, (0, 2, 1)))
        return from_numpy(phys, device=device).permute(0, 2, 1)
    return from_numpy(np.ascontiguousarray(a_np), device=device)


def test_kind_classifier():
    assert dense_matmul_kind((3, 4), (4, 1)) == 0
    assert dense_matmul_kind((3, 4), (1, 3)) == 1
    assert dense_matmul_kind((3, 4), (8, 2)) is None
    assert dense_matmul_kind((2, 3, 4), (12, 4, 1)) == 0
    assert dense_matmul_kind((2, 3, 4), (12, 1, 3)) == 1
    # batch stride is not the packed r*c
    assert dense_matmul_kind((2, 3, 4), (24, 4, 1)) is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
def test_matmul_2d_all_layouts(device, trans_a, trans_b):
    rng = np.random.RandomState(7)
    a_np = rng.randn(7, 9).astype(np.float32)
    b_np = rng.randn(9, 11).astype(np.float32)
    a = _logical(a_np, trans_a, device)
    b = _logical(b_np, trans_b, device)
    np.testing.assert_allclose(
        (a @ b).to_numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
def test_matmul_3d_all_layouts(device, trans_a, trans_b):
    rng = np.random.RandomState(8)
    a_np = rng.randn(3, 7, 9).astype(np.float32)
    b_np = rng.randn(3, 9, 11).astype(np.float32)
    a = _logical3(a_np, trans_a, device)
    b = _logical3(b_np, trans_b, device)
    np.testing.assert_allclose(
        (a @ b).to_numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("trans_b", [False, True])
def test_matmul_3d_2d_all_layouts(device, trans_b):
    rng = np.random.RandomState(9)
    a_np = rng.randn(3, 7, 9).astype(np.float32)
    b_np = rng.randn(9, 11).astype(np.float32)
    a = from_numpy(np.ascontiguousarray(a_np), device=device)
    b = _logical(b_np, trans_b, device)
    np.testing.assert_allclose(
        (a @ b).to_numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("device", DEVICES)
def test_matmul_non_dense_fallback(device):
    rng = np.random.RandomState(10)
    x_np = rng.randn(6, 8, 4).astype(np.float32)
    y_np = rng.randn(4, 5).astype(np.float32)
    x = from_numpy(x_np, device=device)[:, ::2, :]
    y = from_numpy(y_np, device=device)
    np.testing.assert_allclose(
        (x @ y).to_numpy(), x_np[:, ::2, :] @ y_np, rtol=1e-4, atol=1e-4
    )


def _backward_2d(device):
    rng = np.random.RandomState(11)
    a_np = rng.randn(7, 9).astype(np.float32)
    b_np = rng.randn(9, 11).astype(np.float32)
    a_phys = from_numpy(np.ascontiguousarray(a_np.T), device=device, requires_grad=True)
    b_phys = from_numpy(np.ascontiguousarray(b_np.T), device=device, requires_grad=True)
    (a_phys.permute(1, 0) @ b_phys.permute(1, 0)).sum().backward()
    return a_phys.grad.to_numpy(), b_phys.grad.to_numpy()


def _backward_3d(device):
    rng = np.random.RandomState(12)
    a_np = rng.randn(2, 7, 9).astype(np.float32)
    b_np = rng.randn(2, 9, 11).astype(np.float32)
    a_phys = from_numpy(
        np.ascontiguousarray(np.transpose(a_np, (0, 2, 1))),
        device=device,
        requires_grad=True,
    )
    b_phys = from_numpy(
        np.ascontiguousarray(np.transpose(b_np, (0, 2, 1))),
        device=device,
        requires_grad=True,
    )
    (a_phys.permute(0, 2, 1) @ b_phys.permute(0, 2, 1)).sum().backward()
    return a_phys.grad.to_numpy(), b_phys.grad.to_numpy()


def test_backward_transposed_views_cpu_cuda_parity():
    if not cuda_available():
        pytest.skip("CUDA backend is not available")
    for fn in (_backward_2d, _backward_3d):
        cpu = fn(CPU)
        cuda = fn(CUDA)
        for c, g in zip(cpu, cuda):
            np.testing.assert_allclose(g, c, rtol=1e-4, atol=1e-4)
