import numpy as np
import pytest

from mytorch import Device, ShapeError, from_numpy, randn, zeros


def test_from_numpy_roundtrip():
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = from_numpy(array)
    assert tensor.shape == (2, 3)
    assert tensor.device == Device.cpu()
    assert tensor.dtype.name == "float32"
    assert tensor.numel == 6
    np.testing.assert_array_equal(tensor.to_numpy(), array)


def test_to_numpy_returns_copy():
    tensor = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    out = tensor.to_numpy()
    out[0, 0] = 99.0
    assert tensor.to_numpy()[0, 0] == 0.0


def test_view_is_zero_copy():
    tensor = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    view = tensor.view(3, 2)
    np.testing.assert_array_equal(view.to_numpy(), tensor.to_numpy().reshape(3, 2))
    view._impl.numpy_view()[0, 0] = 42.0
    assert tensor.to_numpy()[0, 0] == 42.0


def test_permute_is_zero_copy():
    tensor = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    permuted = tensor.permute(1, 0)
    assert permuted.shape == (3, 2)
    np.testing.assert_array_equal(permuted.to_numpy(), tensor.to_numpy().T)
    permuted._impl.numpy_view()[0, 1] = 7.0
    assert tensor.to_numpy()[1, 0] == 7.0


def test_contiguous_fast_path_and_copy():
    tensor = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    assert tensor.contiguous() is tensor

    permuted = tensor.permute(1, 0)
    assert not permuted.is_contiguous()
    copied = permuted.contiguous()
    assert copied is not permuted
    assert copied.is_contiguous()
    np.testing.assert_array_equal(copied.to_numpy(), tensor.to_numpy().T)


def test_view_requires_contiguous():
    tensor = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    with pytest.raises(ShapeError):
        tensor.permute(1, 0).view(6)


def test_slice_view():
    tensor = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    sliced = tensor._impl.slice((1, slice(0, 2)))
    assert sliced.shape == (2,)
    np.testing.assert_array_equal(sliced.numpy_view(), np.array([3.0, 4.0]))


def test_zeros_and_randn():
    z = zeros((2, 3))
    assert z.shape == (2, 3)
    np.testing.assert_array_equal(z.to_numpy(), np.zeros((2, 3), dtype=np.float32))

    r = randn((4, 5))
    assert r.shape == (4, 5)
    assert r.to_numpy().dtype == np.float32


def test_cuda_follows_m2_availability():
    """同一入口应能建 CUDA 张量；无 GPU 时报错。"""
    from mytorch.ops.cuda.backend import cuda_available

    if not cuda_available():
        with pytest.raises(Exception):
            from_numpy(np.zeros((1,), dtype=np.float32), device=Device.cuda(0))
        return

    t = from_numpy(np.array([1.0, 2.0], dtype=np.float32), device=Device.cuda(0))
    assert t.device.is_cuda
    np.testing.assert_allclose(t.to_numpy(), np.array([1.0, 2.0], dtype=np.float32))
