import numpy as np

from mytorch import from_numpy, no_grad


def test_add_mul_backward():
    a_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b_np = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    a = from_numpy(a_np, requires_grad=True)
    b = from_numpy(b_np, requires_grad=True)

    c = (a + b) * a
    c.sum().backward()

    np.testing.assert_allclose(a.grad.to_numpy(), 2.0 * a_np + b_np)
    np.testing.assert_allclose(b.grad.to_numpy(), a_np)


def test_relu_backward():
    a_np = np.array([[-2.0, -1.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    a = from_numpy(a_np, requires_grad=True)
    a.relu().sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), (a_np > 0).astype(np.float32))


def test_sum_backward_broadcast():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = from_numpy(a_np, requires_grad=True)
    a.sum(1).sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), np.ones_like(a_np))


def test_broadcast_backward():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    b_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    a = from_numpy(a_np, requires_grad=True)
    b = from_numpy(b_np, requires_grad=True)

    (a + b).sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), np.ones_like(a_np))
    np.testing.assert_allclose(b.grad.to_numpy(), np.array([2.0, 2.0, 2.0]))


def test_matmul_backward_2d():
    rng = np.random.RandomState(1)
    a_np = rng.randn(2, 3).astype(np.float32)
    b_np = rng.randn(3, 4).astype(np.float32)
    a = from_numpy(a_np, requires_grad=True)
    b = from_numpy(b_np, requires_grad=True)

    (a @ b).sum().backward()

    grad = np.ones((2, 4), dtype=np.float32)
    np.testing.assert_allclose(a.grad.to_numpy(), grad @ b_np.T, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(b.grad.to_numpy(), a_np.T @ grad, rtol=1e-5, atol=1e-5)


def test_matmul_backward_3d():
    rng = np.random.RandomState(2)
    a_np = rng.randn(2, 2, 3).astype(np.float32)
    b_np = rng.randn(2, 3, 4).astype(np.float32)
    a = from_numpy(a_np, requires_grad=True)
    b = from_numpy(b_np, requires_grad=True)

    (a @ b).sum().backward()

    grad = np.ones((2, 2, 4), dtype=np.float32)
    np.testing.assert_allclose(
        a.grad.to_numpy(), grad @ np.swapaxes(b_np, -1, -2), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        b.grad.to_numpy(), np.swapaxes(a_np, -1, -2) @ grad, rtol=1e-5, atol=1e-5
    )


def test_permute_backward():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = from_numpy(a_np, requires_grad=True)
    a.permute(1, 0).sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), np.ones_like(a_np))


def test_view_backward():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = from_numpy(a_np, requires_grad=True)
    a.view(3, 2).sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), np.ones_like(a_np))


def test_unary_backward():
    a_np = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    a = from_numpy(a_np, requires_grad=True)
    (a.exp() + a.log() + a.tanh() + a.sigmoid()).sum().backward()

    sigmoid = 1.0 / (1.0 + np.exp(-a_np))
    expected = (
        np.exp(a_np)
        + 1.0 / a_np
        + (1.0 - np.tanh(a_np) ** 2)
        + sigmoid * (1.0 - sigmoid)
    )
    np.testing.assert_allclose(a.grad.to_numpy(), expected, rtol=1e-5, atol=1e-5)


def test_no_grad():
    a = from_numpy(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    with no_grad():
        c = a * 2.0
    assert not c.requires_grad
    assert c.grad_fn is None


def test_linear_regression_step():
    rng = np.random.RandomState(3)
    x_np = rng.randn(8, 3).astype(np.float32)
    y_np = rng.randn(8, 1).astype(np.float32)

    x = from_numpy(x_np)
    y = from_numpy(y_np)
    w = from_numpy(np.zeros((3, 1), dtype=np.float32), requires_grad=True)
    b = from_numpy(np.zeros((1,), dtype=np.float32), requires_grad=True)

    pred = x @ w + b
    loss = ((pred - y) ** 2).sum() * (1.0 / x_np.shape[0])
    loss.backward()

    assert w.grad is not None
    assert b.grad is not None
    assert w.grad.shape == (3, 1)
    assert b.grad.shape == (1,)
    assert np.isfinite(w.grad.to_numpy()).all()
    assert np.isfinite(b.grad.to_numpy()).all()

    # 手动 SGD 更新，验证梯度方向可用
    new_w = w.to_numpy() - 0.1 * w.grad.to_numpy()
    assert np.isfinite(new_w).all()
