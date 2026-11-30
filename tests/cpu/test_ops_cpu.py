import numpy as np

from mytorch import from_numpy


def test_add_and_broadcast():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    b_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    a = from_numpy(a_np)
    b = from_numpy(b_np)
    np.testing.assert_allclose((a + b).to_numpy(), a_np + b_np)


def test_mul_sub_div_neg():
    a_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b_np = np.array([[2.0, 2.0], [2.0, 2.0]], dtype=np.float32)
    a = from_numpy(a_np)
    b = from_numpy(b_np)

    np.testing.assert_allclose((a * b).to_numpy(), a_np * b_np)
    np.testing.assert_allclose((a - b).to_numpy(), a_np - b_np)
    np.testing.assert_allclose((a / b).to_numpy(), a_np / b_np)
    np.testing.assert_allclose((-a).to_numpy(), -a_np)


def test_unary_ops():
    a_np = np.array([[-1.0, 0.0, 1.0], [2.0, -2.0, 3.0]], dtype=np.float32)
    a = from_numpy(a_np)

    np.testing.assert_allclose(a.relu().to_numpy(), np.maximum(a_np, 0.0))
    np.testing.assert_allclose(a.exp().to_numpy(), np.exp(a_np), rtol=1e-5)
    np.testing.assert_allclose(a.tanh().to_numpy(), np.tanh(a_np), rtol=1e-5)
    np.testing.assert_allclose(
        a.sigmoid().to_numpy(), 1.0 / (1.0 + np.exp(-a_np)), rtol=1e-5
    )

    positive = from_numpy(np.array([1.0, 2.0, 4.0], dtype=np.float32))
    np.testing.assert_allclose(positive.log().to_numpy(), np.log(positive.to_numpy()))


def test_sum():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = from_numpy(a_np)

    np.testing.assert_allclose(a.sum().to_numpy(), a_np.sum())
    np.testing.assert_allclose(a.sum(0).to_numpy(), a_np.sum(axis=0))
    np.testing.assert_allclose(
        a.sum(1, keepdim=True).to_numpy(), a_np.sum(axis=1, keepdims=True)
    )


def test_matmul_2d():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    b_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = from_numpy(a_np)
    b = from_numpy(b_np)
    np.testing.assert_allclose((a @ b).to_numpy(), a_np @ b_np)


def test_matmul_3d():
    rng = np.random.RandomState(0)
    a_np = rng.randn(2, 2, 3).astype(np.float32)
    b_np = rng.randn(2, 3, 4).astype(np.float32)
    a = from_numpy(a_np)
    b = from_numpy(b_np)
    np.testing.assert_allclose((a @ b).to_numpy(), a_np @ b_np, rtol=1e-5, atol=1e-5)


def test_permuted_ops():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = from_numpy(a_np)
    permuted = a.permute(1, 0)
    np.testing.assert_allclose((permuted * 2.0).to_numpy(), a_np.T * 2.0)
    np.testing.assert_allclose(permuted.sum(0).to_numpy(), a_np.T.sum(axis=0))
