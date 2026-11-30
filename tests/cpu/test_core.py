import numpy as np
import pytest

from mytorch import (
    HOST_ALLOCATOR,
    Device,
    DType,
    HostAllocator,
    HostStorage,
    ShapeError,
    broadcast_shape,
    is_contiguous,
    strides_from_shape,
)


def test_device():
    assert Device.cpu() == Device("cpu")
    assert Device.cuda(0) == Device("cuda", 0)
    assert str(Device.cpu()) == "cpu"
    assert str(Device.cuda(1)) == "cuda:1"
    assert Device.cpu().is_cpu
    assert Device.cuda().is_cuda
    with pytest.raises(ValueError):
        Device("tpu")


def test_dtype():
    assert DType.float32().name == "float32"
    assert DType.float32().itemsize == 4


def test_shape_helpers():
    assert strides_from_shape((2, 3)) == (3, 1)
    assert strides_from_shape(()) == ()
    assert broadcast_shape((2, 1, 3), (1, 4, 3)) == (2, 4, 3)
    assert broadcast_shape((), (2, 3)) == (2, 3)
    assert is_contiguous((2, 3), (3, 1))
    assert not is_contiguous((2, 3), (1, 2))
    with pytest.raises(ShapeError):
        broadcast_shape((2, 3), (4, 3))


def test_host_storage():
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    storage = HostStorage.from_numpy(array)
    assert len(storage) == 6
    assert storage.nbytes == 24
    assert storage.data_ptr() > 0
    np.testing.assert_array_equal(storage.array, array.reshape(-1))


def test_host_allocator_roundtrip():
    allocator = HostAllocator()
    alloc = allocator.allocate(16)
    assert alloc.nbytes == 16
    assert alloc.owner is not None
    allocator.free(alloc)
    assert alloc.owner is None
    assert allocator.stats()["alloc_calls"] == 1
    assert allocator.stats()["free_calls"] == 1
    with pytest.raises(ValueError):
        allocator.allocate(3)


def test_global_host_allocator_exists():
    assert isinstance(HOST_ALLOCATOR, HostAllocator)
