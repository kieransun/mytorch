"""对外 API：TrainStepCompiler / compile_train_step。"""

from __future__ import annotations

from .executable import EagerTrainStep, Executable
from .guards import GuardCache, build_guard_key
from .trace import _ensure_device_batch, _model_device, compile_one

CompiledTrainStep = Executable | EagerTrainStep


class TrainStepCompiler:
    """持有 GuardKey cache 的编译器。

    optimize=True 时，compile 会在 trace 后跑 constant folding / identity elimination / CSE / DCE。
    fuse 保留给后续 layout/fusion 决策。
    """

    def __init__(
        self,
        *,
        mode: str = "replay",
        fuse: bool = True,
        optimize: bool = True,
        cache_size_limit: int = 8,
        fallback: bool = False,
    ) -> None:
        if mode not in ("eager", "replay", "graph"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.fuse = bool(fuse)
        self.optimize = bool(optimize)
        self.fallback = bool(fallback)
        self._cache = GuardCache(cache_size_limit)

    def compile(self, model, loss_fn, example_batch) -> CompiledTrainStep:
        if self.mode == "eager":
            return EagerTrainStep(model, loss_fn, fallback=self.fallback)
        device = _model_device(model)
        batch = _ensure_device_batch(example_batch, device)
        key = build_guard_key(model, loss_fn, batch)
        cached = self._cache.get(key)
        if cached is not None:
            cached._stats.cache_hit = True
            return cached
        try:
            exe = compile_one(
                model,
                loss_fn,
                batch,
                mode=self.mode,
                fuse=self.fuse,
                optimize=self.optimize,
                fallback=self.fallback,
            )
        except Exception:
            if not self.fallback:
                raise
            eager = EagerTrainStep(model, loss_fn, fallback=True)
            eager.stats_data.fallback = "compile_fail"
            return eager
        exe._stats.cache_hit = False
        self._cache.put(key, exe)
        return exe

    def stats(self) -> dict:
        return self._cache.stats()

    def close(self) -> None:
        self._cache.clear()


def compile_train_step(
    model,
    loss_fn,
    example_batch,
    *,
    mode: str = "replay",
    fuse: bool = True,
    optimize: bool = True,
) -> CompiledTrainStep:
    """单 key 便捷入口；多 key 缓存用 TrainStepCompiler。
    """
    compiler = TrainStepCompiler(
        mode=mode,
        fuse=fuse,
        optimize=optimize,
        cache_size_limit=1,
    )
    return compiler.compile(model, loss_fn, example_batch)


__all__ = [
    "CompiledTrainStep",
    "TrainStepCompiler",
    "compile_train_step",
    "Executable",
    "EagerTrainStep",
]
