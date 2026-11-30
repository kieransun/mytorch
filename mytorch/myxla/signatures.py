"""Backend primitive 的显式签名表。

Recorder 不能从 TensorImpl 参数猜 read/write 关系，因此每个 backend 方法
必须在这里声明：哪些参数是 outputs/inputs/inouts，哪些是 attrs，哪些是
可选参数（None 表示不传）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import ATOMIC_ACCUM, INPLACE, INTERNAL_ZERO_INIT, RNG


@dataclass(frozen=True)
class PrimSig:
    params: tuple[str, ...]
    outputs: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    inouts: tuple[str, ...] = ()
    attrs: tuple[str, ...] = ()
    optional: frozenset[str] = frozenset()
    effects: frozenset[str] = frozenset()


def _sig(
    params,
    *,
    outputs=(),
    inputs=(),
    inouts=(),
    attrs=(),
    optional=(),
    effects=(),
) -> PrimSig:
    return PrimSig(
        tuple(params),
        tuple(outputs),
        tuple(inputs),
        tuple(inouts),
        tuple(attrs),
        frozenset(optional),
        frozenset(effects),
    )


PRIM_SIGNATURES: dict[str, PrimSig] = {
    "map": _sig(("out", "inp", "op_id"), outputs=("out",), inputs=("inp",), attrs=("op_id",)),
    "zip": _sig(
        ("out", "a", "b", "op_id"),
        outputs=("out",),
        inputs=("a", "b"),
        attrs=("op_id",),
    ),
    "reduce": _sig(
        ("out", "inp", "dim", "op_id"),
        outputs=("out",),
        inputs=("inp",),
        attrs=("dim", "op_id"),
    ),
    "matmul": _sig(
        ("out", "a", "b"),
        outputs=("out",),
        inputs=("a", "b"),
    ),
    "broadcast_to": _sig(
        ("out", "inp"),
        outputs=("out",),
        inputs=("inp",),
    ),
    "pow_scalar": _sig(
        ("out", "inp", "scalar"),
        outputs=("out",),
        inputs=("inp",),
        attrs=("scalar",),
    ),
    "pow_scalar_back": _sig(
        ("out", "inp", "grad", "scalar"),
        outputs=("out",),
        inputs=("inp", "grad"),
        attrs=("scalar",),
    ),
    "dropout_fw": _sig(
        ("out", "inp", "p", "seed", "seed_ptr"),
        outputs=("out",),
        inputs=("inp",),
        attrs=("p",),
        optional=("seed_ptr",),
        effects=(RNG,),
    ),
    "dropout_bw": _sig(
        ("out", "grad", "p", "seed", "seed_ptr"),
        outputs=("out",),
        inputs=("grad",),
        attrs=("p",),
        optional=("seed_ptr",),
        effects=(RNG,),
    ),
    "layernorm_fw": _sig(
        ("out", "var", "mean", "inp", "gamma", "beta", "eps"),
        outputs=("out", "var", "mean"),
        inputs=("inp", "gamma", "beta"),
        attrs=("eps",),
    ),
    "layernorm_bw": _sig(
        ("dx", "dgamma", "dbeta", "grad", "inp", "gamma", "mean", "var", "eps"),
        outputs=("dx",),
        inputs=("grad", "inp", "gamma", "mean", "var"),
        inouts=("dgamma", "dbeta"),
        attrs=("eps",),
        effects=(ATOMIC_ACCUM,),
    ),
    "attn_softmax_fw": _sig(
        ("out", "inp", "mask_future"),
        outputs=("out",),
        inputs=("inp",),
        attrs=("mask_future",),
    ),
    "attn_softmax_bw": _sig(
        ("dx", "softmax_out", "grad"),
        outputs=("dx",),
        inputs=("softmax_out", "grad"),
    ),
    "gather": _sig(
        ("out", "weight", "ids"),
        outputs=("out",),
        inputs=("weight", "ids"),
    ),
    "scatter_add": _sig(
        ("dw", "ids", "grad"),
        inputs=("ids", "grad"),
        inouts=("dw",),
        effects=(ATOMIC_ACCUM,),
    ),
    "cross_entropy_fw": _sig(
        ("loss", "logits", "targets", "rows", "cols", "scale", "weights", "denom"),
        outputs=("loss",),
        inputs=("logits", "targets", "weights", "denom"),
        attrs=("rows", "cols", "scale"),
        optional=("weights", "denom"),
        effects=(INTERNAL_ZERO_INIT,),
    ),
    "cross_entropy_bw": _sig(
        ("dx", "logits", "targets", "rows", "cols", "scale", "weights", "denom"),
        outputs=("dx",),
        inputs=("logits", "targets", "weights", "denom"),
        attrs=("rows", "cols", "scale"),
        optional=("weights", "denom"),
    ),
    "argmax": _sig(
        ("out", "inp", "rows", "cols"),
        outputs=("out",),
        inputs=("inp",),
        attrs=("rows", "cols"),
    ),
    "sgd_step": _sig(
        ("param", "grad", "lr", "momentum", "buf"),
        inputs=("grad",),
        inouts=("param", "buf"),
        attrs=("lr", "momentum"),
        optional=("buf",),
        effects=(INPLACE,),
    ),
    "adam_step": _sig(
        ("param", "grad", "exp_avg", "exp_avg_sq", "lr", "beta1", "beta2", "eps", "bc1", "bc2"),
        inputs=("grad",),
        inouts=("param", "exp_avg", "exp_avg_sq"),
        attrs=("lr", "beta1", "beta2", "eps", "bc1", "bc2"),
        effects=(INPLACE,),
    ),
}


__all__ = ["PrimSig", "PRIM_SIGNATURES"]
