import numpy as np
import pytest

from mytorch import Device, Tensor, from_numpy, full, no_grad


def test_sum_all_is_zero_dim():
    x = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    assert x.sum().shape == ()
    assert x.sum().item() == 15.0
    assert x.sum(0).shape == (3,)
    assert x.sum(1, keepdim=True).shape == (2, 1)


def test_zero_dim_scalar_stays_zero_dim():
    x = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    assert (x.sum() + 1.0).shape == ()
    assert (x.sum() * 2.0).shape == ()


def test_from_numpy_keeps_zero_dim():
    t = from_numpy(np.float32(3.0))
    assert t.shape == ()
    assert t.item() == 3.0


def test_to_accepts_device_string():
    x = from_numpy(np.zeros((2, 2), dtype=np.float32))
    assert x.to("cpu") is x
    assert x.to(Device.cpu()) is x
    with pytest.raises(TypeError):
        x.to(123)


def test_reshape():
    x = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    assert x.reshape(3, 2).shape == (3, 2)
    assert x.reshape((6,)).shape == (6,)
    assert x.permute(1, 0).reshape(6).shape == (6,)
    assert x.reshape(-1).shape == (6,)
    assert x.reshape(-1, 2).shape == (3, 2)
    assert x.reshape(2, -1).shape == (2, 3)


def test_eq_is_elementwise():
    x = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    out = x == 3.0
    assert isinstance(out, Tensor)
    np.testing.assert_array_equal(out.to_numpy(), (np.arange(6).reshape(2, 3) == 3).astype(np.float32))
    np.testing.assert_array_equal((x != 3.0).to_numpy(), (np.arange(6).reshape(2, 3) != 3).astype(np.float32))
    with pytest.raises(RuntimeError):
        bool(out)


def test_tensor_is_hashable():
    x = from_numpy(np.zeros((2,), dtype=np.float32))
    assert isinstance(hash(x), int)
    assert {x: 1}[x] == 1


def test_getitem_shapes_and_zero_copy():
    x = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
    row = x[1]
    assert row.shape == (3,)
    np.testing.assert_array_equal(row.to_numpy(), [3.0, 4.0, 5.0])
    row._impl.numpy_view()[0] = 30.0
    assert x.to_numpy()[1, 0] == 30.0


def test_getitem_backward_contiguous():
    x = from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3), requires_grad=True)
    x[1].sum().backward()
    np.testing.assert_array_equal(x.grad.to_numpy(), [[0, 0, 0], [1, 1, 1]])


def test_getitem_backward_strided():
    x = from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), requires_grad=True)
    x[0:2, ::2].sum().backward()
    expected = np.zeros((3, 4), dtype=np.float32)
    expected[0:2, ::2] = 1.0
    np.testing.assert_array_equal(x.grad.to_numpy(), expected)


def test_getitem_backward_of_permuted_view():
    x = from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), requires_grad=True)
    x.permute(1, 0)[1:3].sum().backward()
    expected = np.zeros((3, 4), dtype=np.float32)
    expected[:, 1:3] = 1.0
    np.testing.assert_array_equal(x.grad.to_numpy(), expected)


def test_getitem_rejects_unsupported_index():
    x = from_numpy(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(TypeError):
        x[[0, 1]]
    with pytest.raises(TypeError):
        x[None]
    with pytest.raises(IndexError):
        x[5]


def test_second_backward_without_retain_graph_raises():
    a = from_numpy(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    loss = (a * a).sum()
    loss.backward()
    with pytest.raises(RuntimeError, match="second time"):
        loss.backward()


def test_retain_graph_allows_second_backward():
    a = from_numpy(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    loss = (a * a).sum()
    loss.backward(retain_graph=True)
    loss.backward()
    np.testing.assert_array_equal(a.grad.to_numpy(), [4.0, 8.0])


def test_deep_graph_does_not_recurse():
    a = from_numpy(np.ones(1, dtype=np.float32), requires_grad=True)
    y = a
    for _ in range(3000):
        y = y * 1.0
    y.sum().backward()
    assert a.grad.item() == 1.0


def test_requires_grad_on_non_leaf_raises():
    a = from_numpy(np.array([1.0], dtype=np.float32), requires_grad=True)
    b = a * 2.0
    with pytest.raises(RuntimeError, match="leaf"):
        b.requires_grad_(False)


def test_backward_grad_shape_mismatch():
    a = from_numpy(np.ones((2, 3), dtype=np.float32), requires_grad=True)
    with pytest.raises(RuntimeError, match="grad shape"):
        (a * 2.0).backward(from_numpy(np.ones((3, 2), dtype=np.float32)))
