"""CPU backend：numpy 实现。

使用 numpy 的向量化/ufunc/BLAS 内核；fused/自定义 kernel 可在同一
Backend 接口下用 numba 实现。

所有算子直接写入调用方分配的 out，不产生全尺寸临时数组。
"""

from __future__ import annotations

import numpy as np

from ...tensor.impl import TensorImpl
from ..op_id import OpId


def _sigmoid_into(x: np.ndarray, out: np.ndarray) -> None:
    pos = x >= 0
    if np.any(pos):
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    neg = ~pos
    if np.any(neg):
        exp_x = np.exp(x[neg])
        out[neg] = exp_x / (1.0 + exp_x)


_GELU_C = 0.7978845608028654  # sqrt(2/pi)
_GELU_K = 0.044715


def _gelu_into(x: np.ndarray, out: np.ndarray) -> None:
    inner = _GELU_C * (x + _GELU_K * x * x * x)
    np.tanh(inner, out=out)
    np.add(out, np.float32(1.0), out=out)
    np.multiply(out, x, out=out)
    np.multiply(out, np.float32(0.5), out=out)


def _gelu_back_into(x: np.ndarray, g: np.ndarray, out: np.ndarray) -> None:
    # d/dx = 0.5*(1+tanh(c)) + 0.5*x*(1-tanh(c)^2)*c'
    inner = _GELU_C * (x + _GELU_K * x * x * x)
    t = np.tanh(inner)
    d_inner = _GELU_C * (1.0 + 3.0 * _GELU_K * x * x)
    grad = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner
    np.multiply(g, grad, out=out)


def _relu_back_into(x: np.ndarray, g: np.ndarray, out: np.ndarray) -> None:
    np.copyto(out, g)
    np.copyto(out, np.float32(0.0), where=(x <= 0))


def _tanh_back_into(y: np.ndarray, g: np.ndarray, out: np.ndarray) -> None:
    np.multiply(y, y, out=out)
    np.subtract(np.float32(1.0), out, out=out)
    np.multiply(g, out, out=out)


def _sigmoid_back_into(y: np.ndarray, g: np.ndarray, out: np.ndarray) -> None:
    np.subtract(np.float32(1.0), y, out=out)
    np.multiply(out, y, out=out)
    np.multiply(out, g, out=out)


def _inv_back_into(x: np.ndarray, g: np.ndarray, out: np.ndarray) -> None:
    np.multiply(x, x, out=out)
    np.divide(g, out, out=out)
    np.negative(out, out=out)


def _pow_back_into(x: np.ndarray, g: np.ndarray, scalar: float, out: np.ndarray) -> None:
    np.power(x, scalar - 1.0, out=out)
    np.multiply(out, g, out=out)
    np.multiply(out, np.float32(scalar), out=out)


_MAP_FUNCS = {
    OpId.ID: lambda x, out: np.copyto(out, x),
    OpId.NEG: lambda x, out: np.negative(x, out=out),
    OpId.RELU: lambda x, out: np.maximum(x, np.float32(0.0), out=out),
    OpId.EXP: lambda x, out: np.exp(x, out=out),
    OpId.LOG: lambda x, out: np.log(x, out=out),
    OpId.TANH: lambda x, out: np.tanh(x, out=out),
    OpId.SIGMOID: _sigmoid_into,
    OpId.INV: lambda x, out: np.reciprocal(x, out=out),
    OpId.GELU: _gelu_into,
}

_ZIP_FUNCS = {
    OpId.ADD: lambda a, b, out: np.add(a, b, out=out),
    OpId.MUL: lambda a, b, out: np.multiply(a, b, out=out),
    OpId.POW: lambda a, b, out: np.power(a, b, out=out),
    OpId.SUB: lambda a, b, out: np.subtract(a, b, out=out),
    OpId.DIV: lambda a, b, out: np.divide(a, b, out=out),
    OpId.RELU_BACK: _relu_back_into,
    OpId.LOG_BACK: lambda a, b, out: np.divide(b, a, out=out),
    OpId.TANH_BACK: _tanh_back_into,
    OpId.SIGMOID_BACK: _sigmoid_back_into,
    OpId.INV_BACK: _inv_back_into,
    OpId.GELU_BACK: _gelu_back_into,
    OpId.EQ: lambda a, b, out: np.equal(a, b, out=out, casting="unsafe"),
    OpId.NE: lambda a, b, out: np.not_equal(a, b, out=out, casting="unsafe"),
}

_REDUCE_FUNCS = {
    OpId.SUM: np.sum,
}


class CpuBackend:
    """numpy CPU backend。"""

    def map(self, out: TensorImpl, inp: TensorImpl, op_id: int) -> None:
        func = _MAP_FUNCS[OpId(op_id)]
        func(inp.numpy_view(), out.numpy_view())

    def zip(
        self,
        out: TensorImpl,
        a: TensorImpl,
        b: TensorImpl,
        op_id: int,
    ) -> None:
        func = _ZIP_FUNCS[OpId(op_id)]
        func(a.numpy_view(), b.numpy_view(), out.numpy_view())

    def reduce(
        self,
        out: TensorImpl,
        inp: TensorImpl,
        dim: int,
        op_id: int,
    ) -> None:
        func = _REDUCE_FUNCS[OpId(op_id)]
        func(inp.numpy_view(), axis=dim, keepdims=True, out=out.numpy_view())

    def matmul(
        self,
        out: TensorImpl,
        a: TensorImpl,
        b: TensorImpl,
    ) -> None:
        np.matmul(a.numpy_view(), b.numpy_view(), out=out.numpy_view())

    def broadcast_to(self, out: TensorImpl, inp: TensorImpl) -> None:
        np.copyto(out.numpy_view(), np.broadcast_to(inp.numpy_view(), out.shape))

    def pow_scalar(
        self,
        out: TensorImpl,
        inp: TensorImpl,
        scalar: float,
    ) -> None:
        np.power(inp.numpy_view(), np.float32(scalar), out=out.numpy_view())

    def pow_scalar_back(
        self,
        out: TensorImpl,
        inp: TensorImpl,
        grad: TensorImpl,
        scalar: float,
    ) -> None:
        _pow_back_into(inp.numpy_view(), grad.numpy_view(), scalar, out.numpy_view())

    def dropout_fw(
        self,
        out: TensorImpl,
        inp: TensorImpl,
        p: float,
        seed: int,
        seed_ptr: int = 0,
    ) -> None:
        if int(seed_ptr) != 0:
            raise ValueError("CPU dropout does not support device seed")
        x = inp.numpy_view()
        if p <= 0.0:
            out.numpy_view()[...] = x
            return
        rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
        keep = (rng.random_sample(x.size) >= p).astype(np.float32) * np.float32(
            1.0 / (1.0 - p)
        )
        out.numpy_view()[...] = x * keep.reshape(x.shape)

    def dropout_bw(
        self,
        out: TensorImpl,
        grad: TensorImpl,
        p: float,
        seed: int,
        seed_ptr: int = 0,
    ) -> None:
        if int(seed_ptr) != 0:
            raise ValueError("CPU dropout does not support device seed")
        g = grad.numpy_view()
        if p <= 0.0:
            out.numpy_view()[...] = g
            return
        rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
        keep = (rng.random_sample(g.size) >= p).astype(np.float32) * np.float32(
            1.0 / (1.0 - p)
        )
        out.numpy_view()[...] = g * keep.reshape(g.shape)

    # ---- 模型层算子 ----
    def gather(self, out: TensorImpl, weight: TensorImpl, ids: TensorImpl) -> None:
        rows, dim = weight.shape
        idx = ids.numpy_view().astype(np.int64).reshape(-1)
        out.numpy_view().reshape(-1, dim)[...] = weight.numpy_view()[idx]

    def scatter_add(self, dw: TensorImpl, ids: TensorImpl, grad: TensorImpl) -> None:
        dim = dw.shape[1]
        idx = ids.numpy_view().astype(np.int64).reshape(-1)
        np.add.at(dw.numpy_view(), idx, grad.numpy_view().reshape(-1, dim))

    def cross_entropy_fw(
        self, loss: TensorImpl, logits: TensorImpl, targets: TensorImpl,
        rows: int, cols: int, scale: float, weights=None, denom=None,
    ) -> None:
        x = logits.numpy_view().reshape(rows, cols)
        m = x.max(axis=1, keepdims=True)
        lse = m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))
        t = targets.numpy_view().astype(np.int64).reshape(-1)
        per_row = lse.reshape(-1) - x[np.arange(rows), t]
        if weights is not None:
            w = weights.numpy_view().reshape(-1)
            total = float(denom.numpy_view()) if denom is not None else float(w.sum())
            value = float((per_row * w).sum()) / max(total, 1e-12)
        else:
            value = float(per_row.sum()) * scale
        loss.numpy_view()[...] = np.float32(value)

    def cross_entropy_bw(
        self, dx: TensorImpl, logits: TensorImpl, targets: TensorImpl,
        rows: int, cols: int, scale: float, weights=None, denom=None,
    ) -> None:
        x = logits.numpy_view().reshape(rows, cols)
        m = x.max(axis=1, keepdims=True)
        e = np.exp(x - m)
        p = e / e.sum(axis=1, keepdims=True)
        t = targets.numpy_view().astype(np.int64).reshape(-1)
        p[np.arange(rows), t] -= 1.0
        if weights is not None:
            w = weights.numpy_view().reshape(-1)
            total = float(denom.numpy_view()) if denom is not None else float(w.sum())
            p = p * (w / max(total, 1e-12))[:, None]
        else:
            p = p * scale
        dx.numpy_view()[...] = p.reshape(dx.shape)

    def argmax(self, out: TensorImpl, inp: TensorImpl, rows: int, cols: int) -> None:
        idx = inp.numpy_view().reshape(rows, cols).argmax(axis=1)
        out.numpy_view()[...] = idx.astype(np.float32)

    def sgd_step(self, param: TensorImpl, grad: TensorImpl, lr: float,
                 momentum: float, buf) -> None:
        g = grad.numpy_view()
        if buf is None:
            param.numpy_view()[...] -= np.float32(lr) * g
        else:
            b = buf.numpy_view()
            b[...] = np.float32(momentum) * b + g
            param.numpy_view()[...] -= np.float32(lr) * b

    def adam_step(self, param: TensorImpl, grad: TensorImpl, exp_avg: TensorImpl,
                  exp_avg_sq: TensorImpl, lr: float, beta1: float, beta2: float,
                  eps: float, bc1: float, bc2: float) -> None:
        g = grad.numpy_view()
        m = exp_avg.numpy_view()
        v = exp_avg_sq.numpy_view()
        m[...] = np.float32(beta1) * m + np.float32(1.0 - beta1) * g
        v[...] = np.float32(beta2) * v + np.float32(1.0 - beta2) * g * g
        param.numpy_view()[...] -= (
            np.float32(lr) * (m / np.float32(bc1)) / (np.sqrt(v / np.float32(bc2)) + np.float32(eps))
        )

    # ---- fused kernels 的 CPU 参考实现（供 CPU/CUDA 对账）----
    def layernorm_fw(
        self, out: TensorImpl, var: TensorImpl, mean: TensorImpl,
        inp: TensorImpl, gamma: TensorImpl, beta: TensorImpl, eps: float,
    ) -> None:
        x = inp.numpy_view()
        rows = inp.numel // inp.shape[-1] if inp.ndim else 1
        xf = x.reshape(rows, -1)
        m = xf.mean(axis=1, keepdims=True)
        v = xf.var(axis=1, keepdims=True)
        y = (xf - m) / np.sqrt(v + eps) * gamma.numpy_view() + beta.numpy_view()
        out.numpy_view()[...] = y.reshape(x.shape)
        mean.numpy_view()[...] = m.reshape(-1)
        var.numpy_view()[...] = v.reshape(-1)

    def layernorm_bw(
        self, dx: TensorImpl, dgamma: TensorImpl, dbeta: TensorImpl,
        grad: TensorImpl, inp: TensorImpl, gamma: TensorImpl,
        mean: TensorImpl, var: TensorImpl, eps: float,
    ) -> None:
        x = inp.numpy_view()
        rows = inp.numel // inp.shape[-1] if inp.ndim else 1
        d = x.shape[-1]
        xf = x.reshape(rows, d)
        gf = grad.numpy_view().reshape(rows, d)
        m = mean.numpy_view().reshape(rows, 1)
        rstd = 1.0 / np.sqrt(var.numpy_view().reshape(rows, 1) + eps)
        xhat = (xf - m) * rstd
        gy = gf * gamma.numpy_view()
        mean_gy = gy.mean(axis=1, keepdims=True)
        mean_gyx = (gy * xhat).mean(axis=1, keepdims=True)
        dx.numpy_view()[...] = (
            rstd * (gy - mean_gy - xhat * mean_gyx)
        ).reshape(x.shape)
        dgamma.numpy_view()[...] += (gf * xhat).sum(axis=0)
        dbeta.numpy_view()[...] += gf.sum(axis=0)

    def attn_softmax_fw(self, out: TensorImpl, inp: TensorImpl, mask_future: bool) -> None:
        x = inp.numpy_view()
        cols = x.shape[-1]
        rows = inp.numel // cols
        xf = x.reshape(rows, cols)
        if mask_future:
            keep = np.arange(cols)[None, :] <= (np.arange(rows) % cols)[:, None]
            z = np.where(keep, xf, -np.inf)
        else:
            keep = None
            z = xf
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        if keep is not None:
            e = e * keep
        out.numpy_view()[...] = (e / e.sum(axis=1, keepdims=True)).reshape(x.shape)

    def attn_softmax_bw(self, dx: TensorImpl, softmax_out: TensorImpl, grad: TensorImpl) -> None:
        y = softmax_out.numpy_view()
        cols = y.shape[-1]
        rows = softmax_out.numel // cols
        yf = y.reshape(rows, cols)
        gf = grad.numpy_view().reshape(rows, cols)
        s = (gf * yf).sum(axis=1, keepdims=True)
        dx.numpy_view()[...] = (yf * (gf - s)).reshape(y.shape)


__all__ = ["CpuBackend"]
