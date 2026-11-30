import numpy as np
import pytest

from mytorch import Device, from_numpy, full, zeros
from mytorch.ops.cuda.backend import cuda_available

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA memory pools are not available"
)

CUDA = Device.cuda(0)


def test_relu_add_forward_backward():
    a_np = np.array([[-1.0, 2.0], [3.0, -4.0]], dtype=np.float32)
    b_np = np.array([[1.0, -2.0], [1.0, 1.0]], dtype=np.float32)

    a = from_numpy(a_np, device=CUDA, requires_grad=True)
    b = from_numpy(b_np, device=CUDA, requires_grad=True)

    y = (a + b).relu()
    expected = np.maximum(a_np + b_np, 0.0)
    np.testing.assert_allclose(y.to_numpy(), expected)

    grad_np = np.ones_like(expected)
    y.backward(from_numpy(grad_np, device=CUDA))

    mask = (a_np + b_np) > 0
    np.testing.assert_allclose(a.grad.to_numpy(), mask.astype(np.float32))
    np.testing.assert_allclose(b.grad.to_numpy(), mask.astype(np.float32))


def test_strided_map():
    x_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    x = from_numpy(x_np, device=CUDA)
    y = x.permute(1, 0).relu()
    np.testing.assert_allclose(y.to_numpy(), np.maximum(x_np.T, 0.0))


def test_broadcast_zip():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    b_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    a = from_numpy(a_np, device=CUDA)
    b = from_numpy(b_np, device=CUDA)
    np.testing.assert_allclose((a + b).to_numpy(), a_np + b_np)


def test_zeros_and_full():
    z = zeros((2, 3), device=CUDA)
    np.testing.assert_array_equal(z.to_numpy(), np.zeros((2, 3), dtype=np.float32))

    f = full((2, 2), 3.5, device=CUDA)
    np.testing.assert_allclose(f.to_numpy(), np.full((2, 2), 3.5, dtype=np.float32))


def test_to_device_roundtrip_and_backward():
    a_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    cpu = from_numpy(a_np, requires_grad=True)
    gpu = cpu.to(CUDA)
    assert gpu.device.is_cuda

    out = gpu * gpu
    out.backward(from_numpy(np.ones_like(a_np), device=CUDA))
    np.testing.assert_allclose(cpu.grad.to_numpy(), 2.0 * a_np)

    back = gpu.to(Device.cpu())
    assert back.device.is_cpu
    np.testing.assert_allclose(back.to_numpy(), a_np)
