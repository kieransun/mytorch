import sys

import mytorch


def test_import_is_cpu_only():
    forbidden_prefixes = ("pycuda", "torch", "numba", "mytorch.backend", "mytorch.autodiff")
    loaded = [
        name
        for name in sys.modules
        if any(name == p or name.startswith(p + ".") for p in forbidden_prefixes)
    ]
    assert loaded == [], f"unexpected modules loaded: {loaded}"


def test_public_api():
    assert mytorch.Tensor is not None
    assert mytorch.Device.cpu().is_cpu
    assert callable(mytorch.from_numpy)
    assert callable(mytorch.zeros)
    assert callable(mytorch.no_grad)
