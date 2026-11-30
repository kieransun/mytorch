"""捕获监听点的安装/卸载。

backend 只覆盖 primitive launch；storage 分配、fill、H2D/D2H 需要额外
监听。这里不改 core 代码，只在 capture 期间临时安装。
"""

from __future__ import annotations

from contextlib import contextmanager

from ..storage import cuda_runtime
from ..storage import storage as storage_mod


@contextmanager
def install_listeners(recorder):
    old_alloc, old_fill = storage_mod.set_storage_listeners(
        alloc=recorder.on_alloc,
        fill=recorder.on_cpu_fill,
    )
    old_runtime = cuda_runtime.set_runtime_listener(recorder.on_runtime)
    try:
        yield
    finally:
        storage_mod.set_storage_listeners(alloc=old_alloc, fill=old_fill)
        cuda_runtime.set_runtime_listener(old_runtime)


__all__ = ["install_listeners"]
