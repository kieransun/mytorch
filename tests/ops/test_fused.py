import numpy as np
import pytest

from mytorch import Device, from_numpy, zeros
from mytorch.ops.cuda.backend import cuda_available
from mytorch.ops.dispatch import get_backend

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA backend is not available"
)

CPU = Device.cpu()
CUDA = Device.cuda(0)
rng = np.random.RandomState(5)
EPS = 1e-5


def _impls(array):
    arr = np.asarray(array, np.float32)
    return from_numpy(arr)._impl, from_numpy(arr, device=CUDA)._impl


def test_layernorm_forward_and_backward():
    b, t, d = 2, 5, 16
    rows = b * t
    x_np = rng.randn(b, t, d).astype(np.float32)
    gamma_np = rng.uniform(0.5, 1.5, d).astype(np.float32)
    beta_np = rng.uniform(-0.5, 0.5, d).astype(np.float32)
    grad_np = rng.randn(b, t, d).astype(np.float32)

    x_c, x_g = _impls(x_np)
    g_c, g_g = _impls(gamma_np)
    b_c, b_g = _impls(beta_np)
    gr_c, gr_g = _impls(grad_np)

    out_c, out_g = zeros((b, t, d)), zeros((b, t, d), device=CUDA)
    var_c, var_g = zeros((rows,)), zeros((rows,), device=CUDA)
    mean_c, mean_g = zeros((rows,)), zeros((rows,), device=CUDA)

    get_backend(CPU).layernorm_fw(out_c._impl, var_c._impl, mean_c._impl, x_c, g_c, b_c, EPS)
    get_backend(CUDA).layernorm_fw(out_g._impl, var_g._impl, mean_g._impl, x_g, g_g, b_g, EPS)

    xf = x_np.reshape(rows, d)
    mean = xf.mean(1, keepdims=True)
    var = xf.var(1, keepdims=True)
    expected = ((xf - mean) / np.sqrt(var + EPS) * gamma_np + beta_np).reshape(b, t, d)

    np.testing.assert_allclose(out_g.to_numpy(), expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out_c.to_numpy(), out_g.to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(mean_g.to_numpy(), mean.reshape(-1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(var_g.to_numpy(), var.reshape(-1), rtol=1e-4, atol=1e-4)

    dx_c, dx_g = zeros((b, t, d)), zeros((b, t, d), device=CUDA)
    dgamma_c, dgamma_g = zeros((d,)), zeros((d,), device=CUDA)
    dbeta_c, dbeta_g = zeros((d,)), zeros((d,), device=CUDA)
    get_backend(CPU).layernorm_bw(
        dx_c._impl, dgamma_c._impl, dbeta_c._impl, gr_c, x_c, g_c, mean_c._impl, var_c._impl, EPS
    )
    get_backend(CUDA).layernorm_bw(
        dx_g._impl, dgamma_g._impl, dbeta_g._impl, gr_g, x_g, g_g, mean_g._impl, var_g._impl, EPS
    )

    rstd = 1.0 / np.sqrt(var + EPS)
    xhat = (xf - mean) * rstd
    gf = grad_np.reshape(rows, d)
    gy = gf * gamma_np
    dx_expected = (
        rstd * (gy - gy.mean(1, keepdims=True) - xhat * (gy * xhat).mean(1, keepdims=True))
    ).reshape(b, t, d)
    np.testing.assert_allclose(dx_g.to_numpy(), dx_expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dgamma_g.to_numpy(), (gf * xhat).sum(0), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(dbeta_g.to_numpy(), gf.sum(0), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(dx_c.to_numpy(), dx_g.to_numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("mask_future", [False, True])
def test_softmax_forward_and_backward(mask_future):
    shape = (2, 3, 4, 4)
    cols = shape[-1]
    x_np = (rng.randn(*shape) * 3).astype(np.float32)
    grad_np = rng.randn(*shape).astype(np.float32)
    x_c, x_g = _impls(x_np)
    gr_c, gr_g = _impls(grad_np)

    out_c, out_g = zeros(shape), zeros(shape, device=CUDA)
    get_backend(CPU).attn_softmax_fw(out_c._impl, x_c, mask_future)
    get_backend(CUDA).attn_softmax_fw(out_g._impl, x_g, mask_future)

    rows = int(np.prod(shape[:-1]))
    xf = x_np.reshape(rows, cols)
    if mask_future:
        keep = np.arange(cols)[None, :] <= (np.arange(rows) % cols)[:, None]
        z = np.where(keep, xf, -np.inf)
    else:
        keep = None
        z = xf
    e = np.exp(z - z.max(1, keepdims=True))
    if keep is not None:
        e = e * keep
    expected = (e / e.sum(1, keepdims=True)).reshape(shape)

    np.testing.assert_allclose(out_g.to_numpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out_c.to_numpy(), out_g.to_numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        out_g.to_numpy().reshape(rows, cols).sum(1), np.ones(rows), rtol=1e-5
    )

    dx_c, dx_g = zeros(shape), zeros(shape, device=CUDA)
    get_backend(CPU).attn_softmax_bw(dx_c._impl, out_c._impl, gr_c)
    get_backend(CUDA).attn_softmax_bw(dx_g._impl, out_g._impl, gr_g)

    y = out_c.to_numpy().reshape(rows, cols)
    g = grad_np.reshape(rows, cols)
    bw_expected = (y * (g - (g * y).sum(1, keepdims=True))).reshape(shape)
    np.testing.assert_allclose(dx_g.to_numpy(), bw_expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dx_c.to_numpy(), dx_g.to_numpy(), rtol=1e-6, atol=1e-6)