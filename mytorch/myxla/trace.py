"""生产 compile 流程：一次真实 fwd+bwd -> Graph -> allocating executable。"""

from __future__ import annotations

import gc
import time
from dataclasses import asdict

import numpy as np

from ..core.device import Device
from ..storage import cuda_runtime
from ..tensor import Tensor, from_numpy, no_grad
from .executable import EagerTrainStep, Executable
from .passes import (
    CSEPass,
    ConstantFoldingPass,
    DCEPass,
    IdentityEliminationPass,
    PassManager,
)
from .plan import build_lowering_plan
from .recorder import Recorder, TraceError


def _model_device(model) -> Device:
    for p in model.parameters():
        return p.device
    return Device.cpu()


def _ensure_device_batch(batch, device: Device):
    out = []
    for item in batch:
        if item is None:
            out.append(None)
        elif isinstance(item, Tensor):
            if item.device == device:
                out.append(item)
            else:
                with no_grad():
                    out.append(item.to(device))
        else:
            out.append(from_numpy(np.asarray(item), device=device))
    return tuple(out)


def _prewarm(model, batch) -> None:
    """填充 pos cache 等惰性缓存；这次 forward 不进 IR。"""
    if not batch or batch[0] is None:
        return
    with no_grad():
        model(batch[0])


def compile_one(
    model,
    loss_fn,
    example_batch,
    *,
    mode: str = "replay",
    fuse: bool = True,
    optimize: bool = True,
    fallback: bool = False,
) -> Executable | EagerTrainStep:
    if mode == "eager":
        return EagerTrainStep(model, loss_fn, fallback=fallback)
    if not getattr(model, "training", True):
        raise TraceError("compile requires model.training == True")
    device = _model_device(model)
    batch = _ensure_device_batch(example_batch, device)

    model.zero_grad()
    _prewarm(model, batch)
    model.zero_grad()

    recorder = Recorder(device)
    trace_start = time.perf_counter()
    with recorder.capture():
        loss = loss_fn(model, batch)
        if not isinstance(loss, Tensor):
            raise TraceError("loss_fn must return a Tensor")
        recorder.mark_backward_start()
        loss.backward()
    trace_ms = (time.perf_counter() - trace_start) * 1000.0
    graph = recorder.finish()

    graph.mark_inputs(
        [(t, recorder.value_ref(t)) for t in batch if t is not None]
    )
    graph.mark_params(
        [(name, p, recorder.value_ref(p)) for name, p in model.named_parameters()]
    )
    graph.mark_grads(
        [
            (name, p, recorder.value_ref(p.grad))
            for name, p in model.named_parameters()
            if p.grad is not None
        ]
    )
    graph.mark_outputs([(loss, recorder.value_ref(loss))])

    graph.snapshot()
    del loss
    model.zero_grad()
    recorder.release()
    gc.collect()

    if device.is_cuda and cuda_runtime.extension_available():
        from ..storage.cuda_allocator import get_cuda_allocator

        get_cuda_allocator(device).trim(0)

    pass_stats = []
    optimize_start = time.perf_counter()
    if optimize:
        manager = PassManager(
            [
                ConstantFoldingPass(),
                IdentityEliminationPass(),
                CSEPass(),
                DCEPass(),
            ]
        )
        graph = manager.run(graph)
        pass_stats = [asdict(s) for s in manager.stats]
    plan = build_lowering_plan(graph, pass_stats=pass_stats)
    optimize_ms = (time.perf_counter() - optimize_start) * 1000.0

    exe = Executable(
        graph,
        model,
        loss_fn,
        mode=mode,
        compile_ms=trace_ms + optimize_ms,
        trace_ms=trace_ms,
        fallback=fallback,
        pass_stats=pass_stats,
        plan=plan,
    )
    exe.rebind_grads()
    return exe


__all__ = ["compile_one"]
