import numpy as np
import pytest

from mytorch import Device, OutOfMemoryError
from mytorch.storage.cuda_allocator import get_cuda_allocator
from mytorch.ops.cuda.backend import cuda_available

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA memory pools are not available"
)


def test_allocator_roundtrip_and_stats():
    allocator = get_cuda_allocator(Device.cuda(0))
    alloc = allocator.allocate(256)
    assert alloc.ptr != 0
    assert alloc.nbytes == 256

    allocator.free(alloc)
    stats = allocator.stats()
    assert stats["alloc_calls"] >= 1
    assert stats["free_calls"] >= 1


def test_oom_raises_out_of_memory_and_recovers():
    allocator = get_cuda_allocator(Device.cuda(0))
    before = allocator.stats()["oom_calls"]

    # 1 TiB 在任何消费级卡上都不可能成功
    with pytest.raises(OutOfMemoryError):
        allocator.allocate(1 << 40)

    stats = allocator.stats()
    assert stats["oom_calls"] == before + 1

    # 失败后分配器仍然可用
    alloc = allocator.allocate(256)
    assert alloc.ptr != 0
    allocator.free(alloc)
