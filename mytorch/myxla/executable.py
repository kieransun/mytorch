"""allocating interpreter：按 IR 顺序调用真实 backend 的参考实现。"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..core.device import Device
from ..core.shape import prod
from ..nn.dropout import next_seed
from ..ops.dispatch import get_backend
from ..storage import cuda_runtime
from ..storage.cuda import CudaStorage
from ..storage.storage import HostStorage, Storage
from ..tensor import Tensor, from_numpy
from ..tensor.impl import TensorImpl
from .graph import CudaGraph
from .ir import BOUNDARY, Prim, ValueRef
from .plan import LoweringPlan, build_seed_slots
from .recorder import TraceError, UnsupportedPrimError
from .signatures import PRIM_SIGNATURES
from .staging import StagingBuffer
from .stats import StepStats


def _parse_device(value: str) -> Device:
    if value == "cpu":
        return Device.cpu()
    kind, _, index = value.partition(":")
    return Device(kind, int(index or 0))


def _alloc_storage(device: Device, nbytes: int) -> Storage:
    numel = int(nbytes) // 4
    if device.is_cpu:
        return HostStorage.empty(numel)
    return CudaStorage.allocate(device, numel)


def _batch_device(model) -> Device:
    for p in model.parameters():
        return p.device
    return Device.cpu()


def _to_device_batch(batch, device: Device):
    out = []
    for item in batch:
        if item is None:
            out.append(None)
        elif isinstance(item, Tensor):
            out.append(item if item.device == device else item.to(device))
        else:
            out.append(from_numpy(item, device=device))
    return tuple(out)


class Executable:
    """编译产物：允许分配、允许慢，只保证 replay ≈ eager。"""

    def __init__(
        self,
        graph,
        model,
        loss_fn,
        *,
        mode: str = "replay",
        compile_ms: float = 0.0,
        trace_ms: float = 0.0,
        fallback: bool = False,
        pass_stats: list[dict] | None = None,
        plan: LoweringPlan | None = None,
    ) -> None:
        if mode == "graph":
            self._require_graph_mode(graph, plan)
        self.graph = graph
        self.model = model
        self.loss_fn = loss_fn
        self.mode = mode
        self.fallback_enabled = bool(fallback)
        self.device = _parse_device(graph.device)
        self.backend = get_backend(self.device)
        self.param_objects = dict(model.named_parameters())

        self.storages: dict[int, Storage] = {}
        self.slot_storages: list[Storage] = []
        self.impls: dict[ValueRef, TensorImpl] = {}
        self.input_impls: dict[int, TensorImpl] = {}
        self.grad_impls: dict[str, TensorImpl] = {}
        self.output_impls: dict[int, TensorImpl] = {}
        self._staging: dict[int, StagingBuffer] = {}
        self._cuda_graph: CudaGraph | None = None
        self._seed_slots: dict[int, int] = {}
        self._seed_storage: Storage | None = None
        self._seed_staging: StagingBuffer | None = None
        self._seed_count = 0

        self._batch: tuple | None = None
        self._loss_tensor: Tensor | None = None
        self._closed = False
        self._first_step = True
        self.pass_stats = list(pass_stats or [])
        self.plan = plan

        extra = {"passes": self.pass_stats}
        if plan is not None:
            extra["lowering_plan"] = plan.summary()
            extra["peak_workspace_bytes"] = plan.allocation_plan.peak_workspace_bytes
            extra["workspace_slots"] = plan.workspace_slots

        self._stats = StepStats(
            mode=mode,
            real_calls=graph.real_calls,
            recorded_calls=graph.recorded_calls,
            prims=len(graph.prims),
            buffers=len(graph.buffers),
            compile_ms=float(compile_ms),
            trace_ms=float(trace_ms),
            extra=extra,
        )
        self._setup_arena()
        self._prepare_external()
        self._setup_staging()
        self._setup_seed_slots()
        self._build_loss()
        self.rebind_grads()

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    @staticmethod
    def _require_graph_mode(graph, plan) -> None:
        """前置条件：arena、CUDA runtime 可用。"""
        if plan is None:
            raise TraceError("graph mode requires a lowering plan (arena)")
        if not _parse_device(graph.device).is_cuda:
            raise TraceError("graph mode requires a CUDA device")
        if not cuda_runtime.extension_available():
            raise TraceError(
                "graph mode requires the built CUDA runtime extension"
            )

    def _setup_arena(self) -> None:
        """按 allocation plan 预分配 slot arena，replay 内不再分配。"""
        if self.plan is None:
            return
        if self.plan.optimized_graph is not self.graph:
            raise TraceError("lowering plan does not describe this graph")
        allocation = self.plan.allocation_plan
        self.slot_storages = [
            _alloc_storage(self.device, nbytes) for nbytes in allocation.slot_sizes
        ]
        self._stats.workspace_bytes = int(allocation.peak_workspace_bytes)
        self._stats.extra["arena_slots"] = allocation.workspace_slots
        self._stats.extra["arena_bytes"] = int(allocation.peak_workspace_bytes)

    def _prepare_external(self) -> None:
        for bid, meta in self.graph.buffers.items():
            if meta.kind in ("param", "buffer"):
                impl = self.graph.external_impls.get(bid)
                if impl is None:
                    raise TraceError(f"missing external impl for b{bid} ({meta.kind})")
                self.storages[bid] = impl.storage
                self._stats.persistent_bytes += int(meta.nbytes)
            elif meta.kind == "input":
                vr = self.graph.input_bindings.get(bid)
                if vr is None:
                    raise TraceError(f"missing input binding for b{bid}")
                storage = _alloc_storage(self.device, meta.nbytes)
                self.storages[bid] = storage
                impl = TensorImpl(storage, vr.shape, vr.strides, vr.offset)
                self.input_impls[bid] = impl
                self.impls[vr] = impl
                self._stats.persistent_bytes += int(meta.nbytes)
            elif meta.kind == "output":
                vr = self.graph.output_bindings.get(bid)
                if vr is None:
                    raise TraceError(f"missing output binding for b{bid}")
                storage = _alloc_storage(self.device, meta.nbytes)
                self.storages[bid] = storage
                impl = TensorImpl(storage, vr.shape, vr.strides, vr.offset)
                self.output_impls[bid] = impl
                self.impls[vr] = impl
                self._stats.persistent_bytes += int(meta.nbytes)
            # workspace 延迟分配；grad 在下面按 grad_bindings 分配
        for name, (bid, vr) in self.graph.grad_bindings.items():
            storage = self.storages.get(bid)
            if storage is None:
                meta = self.graph.buffers[bid]
                storage = _alloc_storage(self.device, meta.nbytes)
                self.storages[bid] = storage
                self._stats.persistent_bytes += int(meta.nbytes)
            impl = TensorImpl(storage, vr.shape, vr.strides, vr.offset)
            self.grad_impls[name] = impl
            self.impls[vr] = impl

    def _setup_staging(self) -> None:
        if self.mode != "graph":
            return
        for bid in self.graph.inputs:
            nbytes = int(self.graph.buffers[bid].nbytes)
            self._staging[bid] = StagingBuffer(nbytes)

    def _setup_seed_slots(self) -> None:
        """为每个 dropout seed 分配 device slot（fw/bw 共享同一个）。"""
        if self.mode != "graph":
            return
        self._seed_slots = build_seed_slots(self.graph)
        if not self._seed_slots:
            return
        self._seed_count = len(set(self._seed_slots.values()))
        self._seed_storage = _alloc_storage(self.device, self._seed_count * 4)
        self._seed_staging = StagingBuffer(
            self._seed_count * 4, dtype="int32"
        )
        self._stats.extra["seed_slots"] = self._seed_count
        self._stats.extra["seed_bytes"] = self._seed_count * 4

    def _refresh_seed_slots(self) -> None:
        """图外生成新 seed 并上传；graph 内 fw/bw 读同一 slot。"""
        if self._seed_staging is None or self._seed_storage is None:
            return
        seeds = np.fromiter(
            (int(next_seed()) for _ in range(self._seed_count)),
            dtype=np.int32,
            count=self._seed_count,
        )
        self._seed_staging.upload(int(self._seed_storage.data_ptr()), seeds)

    def _build_loss(self) -> None:
        if not self.graph.outputs:
            raise TraceError("graph has no output (loss)")
        bid = self.graph.outputs[0]
        impl = self.output_impls.get(bid)
        if impl is None:
            raise TraceError(f"missing output impl for b{bid}")
        self._loss_tensor = Tensor._from_impl(impl)

    def _impl(self, vr: ValueRef) -> TensorImpl:
        existing = self.impls.get(vr)
        if existing is not None:
            return existing
        storage = self._storage_for(vr.buffer)
        impl = TensorImpl(storage, vr.shape, vr.strides, vr.offset)
        self.impls[vr] = impl
        return impl

    def _storage_for(self, bid: int) -> Storage:
        storage = self.storages.get(bid)
        if storage is not None:
            return storage
        if self.plan is not None:
            allocation = self.plan.allocation_plan.allocations.get(bid)
            if allocation is None or allocation.slot is None:
                raise TraceError(f"workspace buffer b{bid} has no arena slot")
            return self.slot_storages[allocation.slot]
        meta = self.graph.buffers[bid]
        storage = _alloc_storage(self.device, meta.nbytes)
        self.storages[bid] = storage
        self._stats.workspace_bytes += int(meta.nbytes)
        self._stats.allocs_in_replay += 1
        return storage

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def _fill(self, impl: TensorImpl, value: float, numel: int) -> None:
        if numel <= 0:
            return
        if self.device.is_cpu:
            impl.numpy_view()[...] = np.float32(value)
            return
        cuda_runtime.fill(
            int(impl.storage.data_ptr()) + int(impl.offset) * 4,
            float(value),
            int(numel),
        )

    def _build_args(self, prim: Prim) -> list[Any]:
        sig = PRIM_SIGNATURES.get(prim.kind)
        if sig is None:
            raise UnsupportedPrimError(f"no signature for {prim.kind!r}")
        args: list[Any] = []
        for name in sig.params:
            if name in prim.arg_values:
                args.append(self._impl(prim.arg_values[name]))
            elif name in prim.dynamic:
                args.append(prim.dynamic[name].value)
            elif name in prim.attrs:
                args.append(prim.attrs[name])
            elif name in sig.optional:
                args.append(self._seed_ptr(prim) if name == "seed_ptr" else None)
            else:
                raise TraceError(f"primitive {prim.kind} missing argument {name!r}")
        return args

    def _seed_ptr(self, prim: Prim) -> int:
        """graph 模式返回 dropout seed 的 device 指针；否则 0 走 host seed。"""
        if self.mode != "graph":
            return 0
        slot = self._seed_slots.get(prim.id)
        if slot is None or self._seed_storage is None:
            return 0
        return int(self._seed_storage.data_ptr()) + slot * 4

    def _run_prim(self, prim: Prim) -> None:
        if prim.kind == "fill":
            out = prim.outputs[0]
            impl = self._impl(out)
            self._fill(impl, float(prim.attrs["value"]), prod(out.shape))
            return
        if prim.kind == "boundary" or BOUNDARY in prim.effects:
            raise UnsupportedPrimError(
                f"boundary primitive {prim.attrs.get('event')!r} is not replayable"
            )
        fn = getattr(self.backend, prim.kind, None)
        if fn is None:
            raise UnsupportedPrimError(f"backend has no method {prim.kind!r}")
        fn(*self._build_args(prim))

    def _refresh_dynamic(self) -> None:
        for dyn in self.graph.dynamic_scalars.values():
            if dyn.name.startswith("dropout_seed"):
                dyn.value = int(next_seed())

    def load_batch(self, batch) -> None:
        if self._closed:
            raise RuntimeError("executable is closed")
        items = [t for t in batch if t is not None]
        if len(items) != len(self.graph.inputs):
            raise ValueError(
                f"batch has {len(items)} non-None tensors, "
                f"compiled step expects {len(self.graph.inputs)}"
            )
        for bid, item in zip(self.graph.inputs, items):
            vr = self.graph.input_bindings[bid]
            impl = self.input_impls[bid]
            arr = self._to_numpy(item)
            if tuple(arr.shape) != tuple(vr.shape):
                raise ValueError(
                    f"batch shape {arr.shape} does not match compiled input {vr.shape}"
                )
            if self.mode == "graph":
                self._stage_input(bid, impl, arr)
            else:
                self._write_impl(impl, arr)
        self._batch = tuple(batch)

    def _stage_input(self, bid: int, impl: TensorImpl, arr: np.ndarray) -> None:
        if impl.offset != 0 or not impl.is_contiguous():
            raise UnsupportedPrimError(
                "graph mode only supports contiguous, zero-offset CUDA inputs"
            )
        if not isinstance(impl.storage, CudaStorage):
            raise UnsupportedPrimError("CUDA input buffer is not CudaStorage")
        self._staging[bid].upload(
            int(impl.storage.data_ptr()) + int(impl.offset) * 4, arr
        )

    @staticmethod
    def _to_numpy(item) -> np.ndarray:
        if isinstance(item, Tensor):
            return np.asarray(item.to_numpy(), dtype=np.float32)
        return np.asarray(item, dtype=np.float32)

    def _write_impl(self, impl: TensorImpl, arr: np.ndarray) -> None:
        if self.device.is_cpu:
            impl.numpy_view()[...] = arr
            return
        if impl.offset != 0 or not impl.is_contiguous():
            raise UnsupportedPrimError(
                "S1 load_batch only supports contiguous, zero-offset CUDA inputs"
            )
        if not isinstance(impl.storage, CudaStorage):
            raise UnsupportedPrimError("CUDA input buffer is not CudaStorage")
        impl.storage.copy_from_numpy(np.ascontiguousarray(arr).reshape(-1))

    def step(self) -> Tensor:
        if self._closed:
            raise RuntimeError("executable is closed")
        if self.mode == "eager":
            return self._run_eager()
        if self.mode == "graph":
            return self._step_graph()
        return self._step_replay()

    def _run_replay(self) -> None:
        self._refresh_dynamic()
        for prim in self.graph.prims:
            self._run_prim(prim)

    def _record_step_time(self, elapsed: float) -> None:
        if self._first_step:
            self._stats.first_step_ms = elapsed
            self._first_step = False
        else:
            self._stats.steady_step_ms = elapsed

    def _step_replay(self) -> Tensor:
        t0 = time.perf_counter()
        sync_before = cuda_runtime.sync_count()
        try:
            self._run_replay()
            self.rebind_grads()
        except Exception:
            self._stats.fallback = "replay_fail"
            if not self.fallback_enabled:
                raise
            return self._run_eager()
        elapsed = (time.perf_counter() - t0) * 1000.0
        self._record_step_time(elapsed)
        self._stats.syncs_in_replay += int(cuda_runtime.sync_count()) - int(sync_before)
        assert self._loss_tensor is not None
        return self._loss_tensor

    def _capture_graph(self) -> None:
        # 首次 capture 前先跑一遍：预热 cuBLAS，同时给出本步结果。
        self._run_replay()
        graph = CudaGraph()
        try:
            graph.capture(self._run_replay)
            graph.replay()
        except BaseException:
            graph.close()
            raise
        self._cuda_graph = graph
        self._stats.extra["graph_captured"] = True

    def _discard_graph(self) -> None:
        if self._cuda_graph is not None:
            self._cuda_graph.close()
            self._cuda_graph = None

    def _step_graph(self) -> Tensor:
        t0 = time.perf_counter()
        sync_before = cuda_runtime.sync_count()
        try:
            self._refresh_seed_slots()
            if self._cuda_graph is None:
                self._capture_graph()
            else:
                self._cuda_graph.replay()
            self.rebind_grads()
        except Exception:
            # capture 失败：abort 已清理 stream，保留同一 plan 降级 replay。
            self._discard_graph()
            self._stats.fallback = "graph_abort"
            self.mode = "replay"
            self._stats.mode = "replay"
            return self._step_replay()
        elapsed = (time.perf_counter() - t0) * 1000.0
        self._record_step_time(elapsed)
        self._stats.syncs_in_replay += int(cuda_runtime.sync_count()) - int(sync_before)
        self._stats.extra["graph_replays"] = (
            int(self._stats.extra.get("graph_replays", 0)) + 1
        )
        assert self._loss_tensor is not None
        return self._loss_tensor

    def _run_eager(self) -> Tensor:
        if self._batch is None:
            raise RuntimeError("load_batch() must be called before step()")
        self.model.zero_grad()
        batch = self._to_device_batch(self._batch)
        loss = self.loss_fn(self.model, batch)
        if not isinstance(loss, Tensor):
            raise TypeError("loss_fn must return a Tensor")
        loss.backward()
        self.mode = "eager"
        self._stats.mode = "eager"
        return loss

    def _to_device_batch(self, batch):
        return _to_device_batch(batch, self.device)

    def rebind_grads(self) -> None:
        for name, impl in self.grad_impls.items():
            param = self.param_objects.get(name)
            if param is None:
                continue
            param.grad = Tensor._from_impl(impl, requires_grad=False, is_leaf=True)

    # ------------------------------------------------------------------
    # 观测 / 生命周期
    # ------------------------------------------------------------------
    def stats_view(self) -> StepStats:
        self._stats.real_calls = self.graph.real_calls
        self._stats.recorded_calls = self.graph.recorded_calls
        self._stats.prims = len(self.graph.prims)
        self._stats.buffers = len(self.graph.buffers)
        return self._stats

    # 兼容 API 命名
    def stats(self) -> StepStats:
        return self.stats_view()

    def dump_ir(self, path: str | None = None) -> str:
        text = self.graph.dump()
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def explain(self) -> dict:
        return {
            "mode": self.mode,
            "device": str(self.device),
            "buffers": len(self.graph.buffers),
            "prims": len(self.graph.prims),
            "inputs": len(self.graph.inputs),
            "outputs": len(self.graph.outputs),
            "saved": sorted(self.graph.saved),
            "workspace_bytes": self._stats.workspace_bytes,
            "arena_slots": len(self.slot_storages),
            "graph_captured": self._cuda_graph is not None,
            "seed_slots": self._seed_count,
            "persistent_bytes": self._stats.persistent_bytes,
            "fallback": self._stats.fallback,
            "passes": self.pass_stats,
            "plan": self.plan.summary() if self.plan is not None else None,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._discard_graph()
        if self._seed_staging is not None:
            self._seed_staging.close()
            self._seed_staging = None
        self._seed_storage = None
        for staging in self._staging.values():
            staging.close()
        self._staging.clear()
        self.storages.clear()
        self.slot_storages.clear()
        self.impls.clear()
        self.input_impls.clear()
        self.grad_impls.clear()
        self.output_impls.clear()
        self._loss_tensor = None


class EagerTrainStep:
    """eager 对照/回退：不编译，直接跑 fwd+bwd。"""

    def __init__(self, model, loss_fn, *, fallback: bool = True) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self._batch = None
        self.mode = "eager"
        self._closed = False
        self.stats_data = StepStats(mode="eager", fallback=None if fallback else "eager")

    def load_batch(self, batch) -> None:
        if self._closed:
            raise RuntimeError("eager step is closed")
        self._batch = tuple(batch)

    def step(self) -> Tensor:
        if self._closed:
            raise RuntimeError("eager step is closed")
        if self._batch is None:
            raise RuntimeError("load_batch() must be called before step()")
        self.model.zero_grad()
        batch = _to_device_batch(self._batch, _batch_device(self.model))
        loss = self.loss_fn(self.model, batch)
        if not isinstance(loss, Tensor):
            raise TypeError("loss_fn must return a Tensor")
        loss.backward()
        return loss

    def rebind_grads(self) -> None:
        return None

    def stats(self) -> StepStats:
        return self.stats_data

    def dump_ir(self, path: str | None = None) -> str:
        text = "eager mode: no IR"
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def explain(self) -> dict:
        return {"mode": "eager"}

    def close(self) -> None:
        self._closed = True


__all__ = ["Executable", "EagerTrainStep"]
