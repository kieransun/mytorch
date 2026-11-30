import numpy as np
import pytest

from mytorch import Device, from_numpy, full, zeros
from mytorch.ops.cuda.backend import cuda_available, cuda_sync_count
from mytorch.storage.cuda_allocator import get_cuda_allocator

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA backend is not available"
)

CUDA = Device.cuda(0)


def test_getitem_and_backward():
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = from_numpy(base, device=CUDA, requires_grad=True)
    np.testing.assert_allclose(x[1].to_numpy(), base[1])
    np.testing.assert_allclose(x[:, 1:3].to_numpy(), base[:, 1:3])

    x[1].backward(from_numpy(np.ones(4, dtype=np.float32), device=CUDA))
    expected = np.zeros_like(base)
    expected[1] = 1.0
    np.testing.assert_allclose(x.grad.to_numpy(), expected)


def test_slice_of_permuted_view_backward():
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = from_numpy(base, device=CUDA, requires_grad=True)
    x.permute(1, 0)[1:3].backward(
        from_numpy(np.ones((2, 3), dtype=np.float32), device=CUDA)
    )
    expected = np.zeros_like(base)
    expected[:, 1:3] = 1.0
    np.testing.assert_allclose(x.grad.to_numpy(), expected)


def test_comparison_ops():
    a = from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=CUDA)
    np.testing.assert_allclose((a == 2.0).to_numpy(), [0.0, 1.0, 0.0])
    np.testing.assert_allclose((a != 2.0).to_numpy(), [1.0, 0.0, 1.0])


def test_no_per_op_sync():
    q = from_numpy(np.ones((32, 32), dtype=np.float32), device=CUDA, requires_grad=True)
    r = from_numpy(np.ones((32, 32), dtype=np.float32), device=CUDA)

    before = cuda_sync_count()
    h = (q * q).relu() + r
    h.permute(1, 0)[1:4]
    assert cuda_sync_count() == before

    h.to_numpy()
    assert cuda_sync_count() == before + 1


def test_ops_do_not_allocate_metadata():
    allocator = get_cuda_allocator(CUDA)
    a = from_numpy(np.zeros((64, 64), dtype=np.float32), device=CUDA)
    b = from_numpy(np.zeros((64, 64), dtype=np.float32), device=CUDA)

    before = allocator.stats()["alloc_calls"]
    c = (a * b).relu()
    after = allocator.stats()["alloc_calls"]
    assert after - before == 2  # 两个输出，没有元数据分配
    assert c.shape == (64, 64)


def test_allocator_mode_and_stream():
    allocator = get_cuda_allocator(CUDA)
    assert allocator.mode in ("async", "fallback")
    assert allocator.stream != 0
    stats = allocator.stats()
    assert isinstance(stats["oom_calls"], int)