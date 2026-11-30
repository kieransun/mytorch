"""MyTorch 训练图编译器。"""

from __future__ import annotations

from .api import (
    CompiledTrainStep,
    EagerTrainStep,
    Executable,
    TrainStepCompiler,
    compile_train_step,
)
from .batch import pad_batch, pad_examples
from .fusion import (
    FusedGroup,
    FusionCost,
    FusionPlan,
    LayoutRequirement,
    RejectedCandidate,
    plan_fusions,
)
from .graph import CudaGraph
from .guards import GuardCache, GuardKey, build_guard_key
from .liveness import (
    AllocationPlan,
    BufferAllocation,
    BufferLiveRange,
    LivenessInfo,
    PlanError,
    allocate_buffers,
    analyze_liveness,
)
from .passes import (
    CSEPass,
    ConstantFoldingPass,
    DCEPass,
    IdentityEliminationPass,
    Pass,
    PassManager,
    PassStats,
)
from .plan import LoweringPlan, build_lowering_plan, build_seed_slots
from .ir import (
    ATOMIC_ACCUM,
    BOUNDARY,
    CONSTANT,
    INPLACE,
    INTERNAL_ZERO_INIT,
    PARTIAL_WRITE,
    PURE,
    RNG,
    ZERO_INIT,
    BufferId,
    BufferMeta,
    DynamicScalar,
    Graph,
    Prim,
    ValueRef,
)
from .recorder import Recorder, TraceError, UnsupportedPrimError
from .stats import StepStats
from .staging import PinnedBuffer, StagingBuffer

__all__ = [
    "compile_train_step",
    "TrainStepCompiler",
    "CompiledTrainStep",
    "Executable",
    "EagerTrainStep",
    "Recorder",
    "TraceError",
    "UnsupportedPrimError",
    "Graph",
    "Prim",
    "BufferMeta",
    "BufferId",
    "ValueRef",
    "DynamicScalar",
    "StepStats",
    "GuardKey",
    "GuardCache",
    "build_guard_key",
    "Pass",
    "PassStats",
    "PassManager",
    "ConstantFoldingPass",
    "IdentityEliminationPass",
    "DCEPass",
    "CSEPass",
    "LoweringPlan",
    "build_lowering_plan",
    "build_seed_slots",
    "FusedGroup",
    "LayoutRequirement",
    "FusionCost",
    "RejectedCandidate",
    "FusionPlan",
    "plan_fusions",
    "LivenessInfo",
    "BufferLiveRange",
    "BufferAllocation",
    "AllocationPlan",
    "analyze_liveness",
    "allocate_buffers",
    "PlanError",
    "CudaGraph",
    "PinnedBuffer",
    "StagingBuffer",
    "pad_batch",
    "pad_examples",
    "PURE",
    "INPLACE",
    "ATOMIC_ACCUM",
    "RNG",
    "ZERO_INIT",
    "CONSTANT",
    "INTERNAL_ZERO_INIT",
    "BOUNDARY",
    "PARTIAL_WRITE",
]
