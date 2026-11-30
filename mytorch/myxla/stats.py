"""统计信息。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class StepStats:
    mode: str = "replay"
    cache_hit: bool = False
    fallback: str | None = None
    real_calls: int = 0
    recorded_calls: int = 0
    prims: int = 0
    buffers: int = 0
    workspace_bytes: int = 0
    persistent_bytes: int = 0
    allocs_in_replay: int = 0
    syncs_in_replay: int = 0
    compile_ms: float = 0.0
    trace_ms: float = 0.0
    first_step_ms: float | None = None
    steady_step_ms: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


__all__ = ["StepStats"]
