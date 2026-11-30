"""CUDA backend：kernel 扩展的 Python 包装。

kernel launch 全部走本模块的 `_ext()`（_cuda_kernels.so）；stream / 显存 /
Graph / 拷贝等运行时原语走 `storage.cuda_runtime`（_cuda_runtime.so）。
两个 .so 通过 C ABI mt_current_stream() 共享同一个 stream。
"""

from __future__ import annotations

from typing import Optional

from ...core.dtype import FLOAT32
from ...core.shape import broadcast_strides, prod
from ...storage.cuda_runtime import (
    allocator_mode as cuda_allocator_mode,
    cuda_available,
    extension_available as cuda_extension_available,
    sync_count as cuda_sync_count,
)
from ...tensor.impl import TensorImpl
from ..copy_layout import head_copy_args, transpose3d_args
from ..matmul_layout import dense_matmul_kind
from ..op_id import OpId

_MODULE = None


def _ext():
    """惰性导入 kernel 扩展 _cuda_kernels。import mytorch 时不会触发。

    失败不缓存：同一进程内重新编译扩展后可以继续使用。
    """
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    try:
        from . import _cuda_kernels as ext
    except Exception as exc:  # pragma: no cover - depends on build env
        raise RuntimeError(
            "CUDA kernels are not built; run: "
            "PYTHON=/path/to/python bash build_cuda.sh"
        ) from exc
    _MODULE = ext
    return ext


def _require_contiguous(op: str, **tensors) -> None:
    for name, t in tensors.items():
        if not t.is_contiguous():
            raise ValueError(f"CUDA {op} requires contiguous {name}")


def _feature_rows(impl: TensorImpl) -> tuple[int, int]:
    if impl.ndim < 1:
        raise ValueError("layernorm requires at least 1 dim")
    d = impl.shape[-1]
    return impl.numel // d, d


def _softmax_rows(impl: TensorImpl) -> tuple[int, int]:
    if impl.ndim < 1:
        raise ValueError("softmax requires at least 1 dim")
    cols = impl.shape[-1]
    return impl.numel // cols, cols


def _data_ptr(impl: TensorImpl) -> int:
    if not impl.device.is_cuda:
        raise TypeError(f"expected a CUDA tensor, got device={impl.device}")
    return impl.storage.data_ptr() + impl.offset * FLOAT32.itemsize


def _tail_broadcast_cols(impl: TensorImpl, out_shape, bstrides) -> int | None:
    """Return cols if impl broadcasts only over leading dims and is a contiguous
    trailing suffix of out_shape; otherwise None.

    Example: (C,) over (B,T,C) -> C; (T,C) over (B,T,C) -> T*C; (1,C) -> C.
    (B,1) over (B,T) -> None (leading B stride is non-zero).
    """
    if impl.numel <= 0 or not impl.is_contiguous():
        return None
    if impl.ndim > len(out_shape) or impl.numel > prod(out_shape):
        return None

    cols = 1
    split = len(out_shape)
    offset = len(out_shape) - impl.ndim
    for i in range(len(out_shape) - 1, -1, -1):
        if int(bstrides[i]) != cols:
            break
        own_dim = impl.shape[i - offset] if i >= offset else 1
        if own_dim != 1 and own_dim != out_shape[i]:
            break
        cols *= int(out_shape[i])
        split = i

    # Every dimension left of the contiguous suffix must be broadcast.
    if any(int(bstrides[i]) != 0 for i in range(split)):
        return None
    if cols != impl.numel:
        return None
    return cols


class CudaBackend:
    """elementwise / reduce / matmul / 模型层算子的 Python 包装。"""

    def map(self, out: TensorImpl, inp: TensorImpl, op_id: int) -> None:
        if out.shape != inp.shape:
            raise ValueError(
                f"map requires equal shapes, got {out.shape} and {inp.shape}"
            )
        ext = _ext()
        out_ptr = _data_ptr(out)
        in_ptr = _data_ptr(inp)
        if out.is_contiguous() and inp.is_contiguous():
            ext.map_flat(out_ptr, in_ptr, out.numel, int(op_id))
            return

        # G4: specialized copy layouts (attention head blocks / 3D transpose).
        if out.is_contiguous() and op_id == int(OpId.ID):
            head = head_copy_args(inp.shape, inp.strides)
            if head is not None:
                ext.copy_head(out_ptr, in_ptr, *head)
                return
            tr = transpose3d_args(inp.shape, inp.strides)
            if tr is not None:
                ext.copy_transpose3d(out_ptr, in_ptr, *tr)
                return

        ext.map_strided(
            out_ptr,
            list(out.shape),
            list(out.strides),
            in_ptr,
            list(inp.shape),
            list(inp.strides),
            out.numel,
            int(op_id),
        )

    def zip(
        self,
        out: TensorImpl,
        a: TensorImpl,
        b: TensorImpl,
        op_id: int,
    ) -> None:
        ext = _ext()
        out_shape = out.shape
        a_shape = out_shape
        b_shape = out_shape
        a_strides = broadcast_strides(a.shape, a.strides, out_shape)
        b_strides = broadcast_strides(b.shape, b.strides, out_shape)
        out_ptr = _data_ptr(out)
        a_ptr = _data_ptr(a)
        b_ptr = _data_ptr(b)

        a_same = a.is_contiguous() and a.shape == out_shape
        b_same = b.is_contiguous() and b.shape == out_shape
        a_cols = None if (a_same or a.numel == 1) else _tail_broadcast_cols(
            a, out_shape, a_strides
        )
        b_cols = None if (b_same or b.numel == 1) else _tail_broadcast_cols(
            b, out_shape, b_strides
        )

        if (
            out.is_contiguous()
            and (a.numel == 1 or a_same)
            and (b.numel == 1 or b_same)
        ):
            # 连续同形或标量广播：flat kernel（避免逐元素算下标）
            ext.zip_bcast(
                out_ptr,
                a_ptr,
                b_ptr,
                out.numel,
                int(op_id),
                a.numel == 1,
                b.numel == 1,
            )
        elif out.is_contiguous() and (
            (a_cols and b_same)
            or (b_cols and a_same)
            or (a_cols and b_cols and a_cols == b_cols)
        ):
            # 尾维广播：out 看成 (rows, cols)，小操作数按 col 读。
            if a_cols and b_same:
                cols, a_tail, b_tail = a_cols, True, False
            elif b_cols and a_same:
                cols, a_tail, b_tail = b_cols, False, True
            else:
                cols, a_tail, b_tail = a_cols, True, True
            ext.zip_tail(
                out_ptr,
                a_ptr,
                b_ptr,
                out.numel // cols,
                cols,
                int(op_id),
                a_tail,
                b_tail,
            )
        else:
            ext.zip_strided(
                out_ptr,
                list(out_shape),
                list(out.strides),
                a_ptr,
                list(a_shape),
                list(a_strides),
                b_ptr,
                list(b_shape),
                list(b_strides),
                out.numel,
                int(op_id),
            )

    # ---- reduce / matmul ----
    def reduce(self, out: TensorImpl, inp: TensorImpl, dim: int, op_id: int) -> None:
        if op_id != int(OpId.SUM):
            raise NotImplementedError(f"CUDA reduce only implements SUM, got {op_id}")
        ext = _ext()
        out_ptr = _data_ptr(out)
        in_ptr = _data_ptr(inp)
        if out.numel == 1 and inp.is_contiguous():
            ext.reduce_all(out_ptr, in_ptr, inp.numel)
            return
        ext.reduce_dim(
            out_ptr,
            list(out.shape),
            list(out.strides),
            in_ptr,
            list(inp.shape),
            list(inp.strides),
            int(dim),
            out.numel,
            inp.shape[dim],
        )

    def _matmul_args(self, out: TensorImpl, a: TensorImpl, b: TensorImpl) -> tuple:
        if not out.is_contiguous():
            raise ValueError("CUDA matmul requires contiguous out")
        kind_a = dense_matmul_kind(a.shape, a.strides)
        kind_b = dense_matmul_kind(b.shape, b.strides)
        if kind_a is None or kind_b is None:
            raise ValueError(
                "CUDA matmul requires dense row/column-major a/b; "
                "call prepare_matmul_operand() first"
            )
        if a.shape[-1] != b.shape[-2]:
            raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
        if a.ndim == 3:
            if b.ndim == 3 and a.shape[0] != b.shape[0]:
                raise ValueError(
                    "batched matmul requires equal batch sizes, "
                    f"got {a.shape[0]} and {b.shape[0]}"
                )
            batch = a.shape[0]
            a_stride = a.shape[1] * a.shape[2]
            b_stride = b.shape[1] * b.shape[2] if b.ndim == 3 else 0
            out_stride = out.shape[1] * out.shape[2]
        else:
            if b.ndim == 3:
                raise ValueError("matmul does not support 2D @ 3D")
            batch = 1
            a_stride = b_stride = out_stride = 0
        m = a.shape[-2]
        k = a.shape[-1]
        n = b.shape[-1]
        # Logical leading dims: row-major -> last dim; column-major -> first dim.
        ld_a = k if kind_a == 0 else m
        ld_b = n if kind_b == 0 else k
        use_gemv = 1 if (
            m == 1 and batch == 1 and kind_a == 0 and kind_b == 0
        ) else 0
        return (
            m, n, k, batch, a_stride, b_stride, out_stride,
            ld_a, ld_b, kind_a, kind_b, use_gemv,
        )

    def matmul(self, out: TensorImpl, a: TensorImpl, b: TensorImpl) -> None:
        """GEMM 的唯一实现：cuBLAS（own 32x32 tiled kernel 已删除）。

        a/b 可以是 dense row-major 或它的精确转置；3D 用
        cublasSgemmStridedBatched 一次算完。M=1 且 batch=1 且两边
        row-major 时走 Sgemv。
        """
        args = self._matmul_args(out, a, b)
        _ext().matmul_blas(
            _data_ptr(out), _data_ptr(a), _data_ptr(b), *args
        )

    def cublas_available(self) -> bool:
        """cuBLAS 扩展是否可用（G0 恢复）。"""
        try:
            return bool(_ext().cublas_available())
        except AttributeError:  # 旧 so 没有该符号
            return False

    def broadcast_to(self, out: TensorImpl, inp: TensorImpl) -> None:
        in_strides = broadcast_strides(inp.shape, inp.strides, out.shape)
        _ext().map_strided(
            _data_ptr(out),
            list(out.shape),
            list(out.strides),
            _data_ptr(inp),
            list(out.shape),
            list(in_strides),
            out.numel,
            int(OpId.ID),
        )

    def pow_scalar(self, out: TensorImpl, inp: TensorImpl, scalar: float) -> None:
        if not (out.is_contiguous() and inp.is_contiguous()):
            raise ValueError("CUDA pow_scalar requires contiguous tensors")
        _ext().pow_scalar(_data_ptr(out), _data_ptr(inp), out.numel, float(scalar))

    def pow_scalar_back(
        self,
        out: TensorImpl,
        inp: TensorImpl,
        grad: TensorImpl,
        scalar: float,
    ) -> None:
        if not (out.is_contiguous() and inp.is_contiguous() and grad.is_contiguous()):
            raise ValueError("CUDA pow_scalar_back requires contiguous tensors")
        _ext().pow_scalar_back(
            _data_ptr(out), _data_ptr(inp), _data_ptr(grad), out.numel, float(scalar)
        )

    def dropout_fw(
        self,
        out: TensorImpl,
        inp: TensorImpl,
        p: float,
        seed: int,
        seed_ptr: int = 0,
    ) -> None:
        if not (out.is_contiguous() and inp.is_contiguous()):
            raise ValueError("CUDA dropout requires contiguous tensors")
        _ext().dropout(
            _data_ptr(out),
            _data_ptr(inp),
            out.numel,
            float(p),
            int(seed),
            int(seed_ptr),
        )

    def dropout_bw(
        self,
        out: TensorImpl,
        grad: TensorImpl,
        p: float,
        seed: int,
        seed_ptr: int = 0,
    ) -> None:
        if not (out.is_contiguous() and grad.is_contiguous()):
            raise ValueError("CUDA dropout backward requires contiguous tensors")
        _ext().dropout_bw(
            _data_ptr(out),
            _data_ptr(grad),
            out.numel,
            float(p),
            int(seed),
            int(seed_ptr),
        )

    # ---- 模型层算子 ----
    def gather(self, out: TensorImpl, weight: TensorImpl, ids: TensorImpl) -> None:
        rows, dim = weight.shape
        _require_contiguous("gather", out=out, weight=weight, ids=ids)
        _ext().gather(
            _data_ptr(out), _data_ptr(weight), _data_ptr(ids), ids.numel, rows, dim
        )

    def scatter_add(self, dw: TensorImpl, ids: TensorImpl, grad: TensorImpl) -> None:
        dim = dw.shape[1]
        _require_contiguous("scatter_add", dw=dw, ids=ids, grad=grad)
        _ext().scatter_add(
            _data_ptr(dw), _data_ptr(ids), _data_ptr(grad), ids.numel, dw.shape[0], dim
        )

    def cross_entropy_fw(
        self, loss, logits, targets, rows: int, cols: int, scale: float,
        weights=None, denom=None,
    ) -> None:
        _require_contiguous("cross_entropy_fw", logits=logits, targets=targets)
        if weights is not None:
            _require_contiguous("cross_entropy_fw", weights=weights)
        _ext().ce_fw(
            _data_ptr(loss),
            _data_ptr(logits),
            _data_ptr(targets),
            rows,
            cols,
            float(scale),
            0 if weights is None else _data_ptr(weights),
            0 if denom is None else _data_ptr(denom),
        )

    def cross_entropy_bw(
        self, dx, logits, targets, rows: int, cols: int, scale: float,
        weights=None, denom=None,
    ) -> None:
        _require_contiguous("cross_entropy_bw", dx=dx, logits=logits, targets=targets)
        if weights is not None:
            _require_contiguous("cross_entropy_bw", weights=weights)
        _ext().ce_bw(
            _data_ptr(dx),
            _data_ptr(logits),
            _data_ptr(targets),
            rows,
            cols,
            float(scale),
            0 if weights is None else _data_ptr(weights),
            0 if denom is None else _data_ptr(denom),
        )

    def argmax(self, out: TensorImpl, inp: TensorImpl, rows: int, cols: int) -> None:
        _require_contiguous("argmax", out=out, inp=inp)
        _ext().argmax(_data_ptr(out), _data_ptr(inp), rows, cols)

    def sgd_step(self, param, grad, lr: float, momentum: float, buf) -> None:
        _require_contiguous("sgd_step", param=param, grad=grad)
        _ext().sgd_step(
            _data_ptr(param),
            _data_ptr(grad),
            param.numel,
            float(lr),
            float(momentum),
            0 if buf is None else _data_ptr(buf),
        )

    def adam_step(self, param, grad, exp_avg, exp_avg_sq, lr, beta1, beta2, eps, bc1, bc2) -> None:
        _require_contiguous("adam_step", param=param, grad=grad, m=exp_avg, v=exp_avg_sq)
        _ext().adam_step(
            _data_ptr(param),
            _data_ptr(grad),
            _data_ptr(exp_avg),
            _data_ptr(exp_avg_sq),
            param.numel,
            float(lr),
            float(beta1),
            float(beta2),
            float(eps),
            float(bc1),
            float(bc2),
        )

    # ---- fused kernels（模型层用）----

    def layernorm_fw(self, out, var, mean, inp, gamma, beta, eps: float) -> None:
        rows, d = _feature_rows(inp)
        for name, t in (("inp", inp), ("gamma", gamma), ("beta", beta), ("out", out)):
            if not t.is_contiguous():
                raise ValueError(f"CUDA layernorm_fw requires contiguous {name}")
        _ext().layernorm_fw(
            _data_ptr(out),
            _data_ptr(var),
            _data_ptr(mean),
            _data_ptr(inp),
            _data_ptr(gamma),
            _data_ptr(beta),
            rows,
            d,
            float(eps),
        )

    def layernorm_bw(self, dx, dgamma, dbeta, grad, inp, gamma, mean, var, eps: float):
        rows, d = _feature_rows(inp)
        for name, t in (("grad", grad), ("inp", inp), ("gamma", gamma), ("dx", dx)):
            if not t.is_contiguous():
                raise ValueError(f"CUDA layernorm_bw requires contiguous {name}")
        _ext().layernorm_bw(
            _data_ptr(dx),
            _data_ptr(dgamma),
            _data_ptr(dbeta),
            _data_ptr(grad),
            _data_ptr(inp),
            _data_ptr(gamma),
            _data_ptr(mean),
            _data_ptr(var),
            rows,
            d,
            float(eps),
        )

    def attn_softmax_fw(self, out, inp, mask_future: bool) -> None:
        rows, cols = _softmax_rows(inp)
        if not (out.is_contiguous() and inp.is_contiguous()):
            raise ValueError("CUDA softmax requires contiguous tensors")
        _ext().softmax_fw(
            _data_ptr(out), _data_ptr(inp), rows, cols, bool(mask_future)
        )

    def attn_softmax_bw(self, dx, softmax_out, grad) -> None:
        rows, cols = _softmax_rows(softmax_out)
        if not (dx.is_contiguous() and softmax_out.is_contiguous() and grad.is_contiguous()):
            raise ValueError("CUDA softmax backward requires contiguous tensors")
        _ext().softmax_bw(
            _data_ptr(dx), _data_ptr(softmax_out), _data_ptr(grad), rows, cols
        )


__all__ = [
    "CudaBackend",
    "cuda_available",
    "cuda_extension_available",
    "cuda_sync_count",
    "cuda_allocator_mode",
    "_ext",
]
