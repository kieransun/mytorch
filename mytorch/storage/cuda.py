"""CUDA 端 Storage。只持句柄，分配走 cuda_allocator，拷贝走 cuda_runtime。"""

from __future__ import annotations

from ..core.device import Device
from ..core.dtype import FLOAT32
from ..core.error import DeviceError
from . import cuda_allocator, cuda_runtime
from .allocation import Allocation
from .storage import Storage, _notify_alloc


class CudaStorage(Storage):
    dtype = FLOAT32

    def __init__(self, alloc: Allocation, device: Device):
        if not device.is_cuda:
            raise DeviceError(f"CudaStorage requires a CUDA device, got {device}")
        self._alloc = alloc
        self.device = device

    @classmethod
    def allocate(cls, device: Device, numel: int) -> "CudaStorage":
        alloc = cuda_allocator.get_cuda_allocator(device).allocate(
            int(numel) * FLOAT32.itemsize
        )
        storage = cls(alloc, device)
        _notify_alloc(storage)
        return storage

    @property
    def nbytes(self) -> int:
        return int(self._alloc.nbytes)

    def data_ptr(self) -> int:
        return int(self._alloc.ptr)

    def fill(self, value: float, numel: int) -> None:
        cuda_runtime.fill(self.data_ptr(), float(value), int(numel))

    def copy_from_numpy(self, array) -> None:
        cuda_runtime.htod(self.data_ptr(), array)

    def copy_to_host(self, out, offset_bytes: int = 0) -> None:
        cuda_runtime.dtoh(self.data_ptr() + int(offset_bytes), out)

    def upload_f32(self, host_array) -> None:
        """异步 H2D，不做 stream 同步（Graph 捕获区外用）。"""
        cuda_runtime.upload_f32(self.data_ptr(), host_array)

    def __len__(self) -> int:
        return int(self._alloc.nbytes) // FLOAT32.itemsize

    def __del__(self):  # 解释器退出期可能失败，忽略
        try:
            alloc = getattr(self, "_alloc", None)
            if alloc is not None and alloc.ptr:
                alloc.allocator.free(alloc)
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"CudaStorage(device={self.device}, numel={len(self)}, "
            f"nbytes={self.nbytes})"
        )


__all__ = ["CudaStorage"]
