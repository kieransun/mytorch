"""S3-2：CUDA Graph / pinned staging 的前置条件与 CPU 侧拒绝。

无 GPU 环境下只能验证：graph 模式被明确拒绝、runtime 原语缺失时报错；
真正的 capture/replay 需要 CUDA 硬件，标为 skip。
"""

from __future__ import annotations

import pytest

from mytorch.storage import cuda_runtime
from mytorch.myxla import (
    CudaGraph,
    Executable,
    PinnedBuffer,
    StagingBuffer,
    TraceError,
    TrainStepCompiler,
    compile_train_step,
)
from mytorch.ops.op_id import OpId
from tests.myxla.s1_utils import make_batch, make_loss_fn, make_model
from tests.myxla.s2_utils import add_buffer, add_fill, add_map, new_graph, vr

cuda_missing = pytest.mark.skipif(
    cuda_runtime.cuda_available(), reason="requires CPU-only environment"
)
extension_missing = pytest.mark.skipif(
    cuda_runtime.extension_available(), reason="requires unbuilt CUDA extension"
)


@cuda_missing
def test_graph_mode_requires_cuda_device():
    with pytest.raises(TraceError, match="CUDA device"):
        compile_train_step(
            make_model(), make_loss_fn(), make_batch(), mode="graph"
        )


@cuda_missing
def test_graph_mode_with_dropout_requires_cuda_device():
    # S3-3 起 p>0 由 device seed 支持，CPU 侧仍然在 CUDA 检查处拒绝。
    with pytest.raises(TraceError, match="CUDA device"):
        compile_train_step(
            make_model(dropout=0.1),
            make_loss_fn(),
            make_batch(),
            mode="graph",
        )


def test_graph_mode_requires_lowering_plan():
    graph = new_graph()
    x = vr(add_buffer(graph, (4,)), (4,))
    out = vr(add_buffer(graph, (4,)), (4,))
    graph.mark_outputs([(None, out)])
    add_fill(graph, x, 1.0)
    add_map(graph, x, out, OpId.NEG)

    with pytest.raises(TraceError, match="lowering plan"):
        Executable(graph, make_model(), make_loss_fn(), mode="graph")


@extension_missing
def test_cuda_graph_requires_runtime_extension():
    with pytest.raises(TraceError, match="CUDA runtime extension"):
        CudaGraph()


@extension_missing
def test_pinned_staging_requires_runtime_extension():
    with pytest.raises(TraceError, match="CUDA runtime extension"):
        PinnedBuffer(64)
    with pytest.raises(TraceError, match="CUDA runtime extension"):
        StagingBuffer(64)


def test_runtime_exposes_graph_abort_and_pinned_api():
    for name in (
        "graph_abort",
        "pinned_alloc",
        "pinned_free",
        "upload_f32_from_ptr",
        "upload_i32_from_ptr",
    ):
        assert callable(getattr(cuda_runtime, name))


def test_graph_mode_is_accepted_by_compiler_construction():
    compiler = TrainStepCompiler(mode="graph")
    try:
        assert compiler.mode == "graph"
    finally:
        compiler.close()


def test_replay_step_reports_no_graph_capture():
    step = compile_train_step(make_model(), make_loss_fn(), make_batch())
    try:
        step.load_batch(make_batch())
        step.step()
        assert step.explain()["graph_captured"] is False
        assert step.stats().allocs_in_replay == 0
    finally:
        step.close()
