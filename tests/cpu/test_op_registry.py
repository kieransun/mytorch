"""op registry：Tensor 只依赖算子名，autograd 负责注册实现。"""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import mytorch as mt
from mytorch.tensor.op_registry import (
    apply_op,
    apply_raw_op,
    registered_ops,
    registered_raw_ops,
)


TENSOR_OPS = {
    "add", "sub", "mul", "div", "neg",
    "relu", "exp", "log", "tanh", "sigmoid", "gelu",
    "pow_scalar", "sum", "matmul",
    "view", "permute", "slice", "copy", "to_device",
}


def test_tensor_calls_registry_without_importing_functions():
    """Tensor 的模块级/方法级 import 里不应再出现 functions。"""
    source = Path(__file__).resolve().parents[2] / "mytorch" / "tensor" / "tensor.py"
    tree = ast.parse(source.read_text())
    bad = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "functions"
    ]
    assert bad == []


def test_functions_register_all_tensor_ops():
    # 第一次调用会触发 autograd 的惰性 loader，把 functions.py 注册进来
    a = mt.from_numpy(np.array([1.0, 2.0], np.float32))
    assert apply_op("add", a, a).to_numpy().tolist() == [2.0, 4.0]
    assert TENSOR_OPS.issubset(set(registered_ops()))


def test_unknown_op_reports_the_name():
    with pytest.raises(RuntimeError, match="not registered"):
        apply_op("definitely_not_an_op")


def test_raw_backend_ops_are_registered():
    assert {"argmax", "eq", "ne", "broadcast_to", "to_numpy"}.issubset(
        set(registered_raw_ops())
    )
    a = mt.from_numpy(np.array([[1.0, 3.0], [2.0, 0.0]], np.float32))
    assert apply_raw_op("argmax", a).to_numpy().tolist() == [1.0, 0.0]


def test_tensor_source_has_no_ops_or_autograd_imports():
    source = Path(__file__).resolve().parents[2] / "mytorch" / "tensor" / "tensor.py"
    tree = ast.parse(source.read_text())
    forbidden = {"ops", "autograd", "engine", "functions"}
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in forbidden:
                bad.append(node.module)
    assert bad == []


def test_autograd_package_reexports_the_same_tensor_class():
    from mytorch.autograd import Tensor as AutogradTensor

    assert AutogradTensor is mt.Tensor
    assert mt.Tensor.__module__ == "mytorch.tensor.tensor"


def test_import_is_lazy_and_first_op_loads_functions():
    """必须在干净子进程里验证：跑过其他测试后 sys.modules 已经不干净。"""
    code = (
        "import sys, numpy as np, mytorch as mt;"
        "before = 'mytorch.autograd.functions' in sys.modules;"
        "a = mt.from_numpy(np.array([1.0], np.float32));"
        "b = a + a;"
        "after = 'mytorch.autograd.functions' in sys.modules;"
        "print(before, after, b.to_numpy().tolist())"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "False True [2.0]"
