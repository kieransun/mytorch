"""公共 API 契约：顶层导出稳定、不泄漏旧符号。"""

import subprocess
import sys

import mytorch


PUBLIC = [
    # core
    "Device", "DType", "FLOAT32",
    "MyTorchError", "ShapeError", "DeviceError", "OutOfMemoryError",
    "prod", "numel", "strides_from_shape", "broadcast_shape",
    "broadcast_strides", "is_contiguous", "index_to_position",
    # 低层存储
    "Allocation", "Allocator", "HostAllocator", "HOST_ALLOCATOR",
    "Storage", "HostStorage", "CudaStorage", "TensorImpl",
    # autograd
    "Tensor", "Function", "Context", "FunctionNode",
    "backward", "no_grad", "enable_grad",
    # 工厂
    "empty", "zeros", "full", "from_numpy", "tensor", "randn",
]

def test_public_names_exist():
    missing = [name for name in PUBLIC if not hasattr(mytorch, name)]
    assert missing == []


def test_all_is_consistent():
    for name in mytorch.__all__:
        assert hasattr(mytorch, name), f"{name} listed in __all__ but missing"
    assert len(mytorch.__all__) == len(set(mytorch.__all__))
    assert not any(name.startswith("_") for name in mytorch.__all__)


def test_import_does_not_pull_heavy_modules():
    """必须在干净解释器里验证：跑过 nn 测试后 sys.modules 已经不干净了。"""
    code = (
        "import sys, mytorch;"
        "heavy = ('pycuda', 'numba', 'torch', 'pybind11');"
        "bad = [m for m in sys.modules "
        "if m.split('.')[0] in heavy or m.startswith('mytorch.nn')];"
        "print(','.join(bad))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "", f"unexpected modules loaded: {out}"