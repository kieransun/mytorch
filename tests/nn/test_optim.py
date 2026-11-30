import numpy as np
import pytest

from mytorch import Device, from_numpy, zeros
from mytorch.autograd import SGD, Adam
from mytorch.nn import clip_grad_norm_

CPU = Device.cpu()
DEVICES = [CPU]
try:
    from mytorch.ops.cuda.backend import cuda_available

    if cuda_available():
        DEVICES.append(Device.cuda(0))
except Exception:  # pragma: no cover
    pass


@pytest.mark.parametrize("device", DEVICES)
def test_adam_matches_reference(device):
    w_np = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    w = from_numpy(w_np, device=device, requires_grad=True)
    opt = Adam([w], lr=0.1, betas=(0.9, 0.999), eps=1e-8)

    ref = w_np.astype(np.float64).copy()
    m = np.zeros_like(ref)
    v = np.zeros_like(ref)
    ptr = w._impl.storage.data_ptr()

    for t in range(1, 6):
        w.zero_grad_()
        (w * w).sum().backward()
        opt.step()

        g = 2 * ref
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        ref = ref - 0.1 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # 与 float64 参考对比（float32 累积误差放宽）
    np.testing.assert_allclose(w.to_numpy(), ref, rtol=5e-4, atol=1e-5)
    assert w._impl.storage.data_ptr() == ptr  # in-place，没有换张量


@pytest.mark.parametrize("device", DEVICES)
def test_sgd_momentum_matches_reference(device):
    w = from_numpy(np.array([1.0], np.float32), device=device, requires_grad=True)
    opt = SGD([w], lr=0.5, momentum=0.9)

    ref = 1.0
    buf = 0.0
    for _ in range(4):
        w.zero_grad_()
        (w * w).sum().backward()
        opt.step()
        buf = 0.9 * buf + 2 * ref
        ref -= 0.5 * buf
    np.testing.assert_allclose(w.to_numpy(), [ref], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_optimizer_skips_none_grad(device):
    a = from_numpy(np.ones(2, np.float32), device=device, requires_grad=True)
    b = from_numpy(np.ones(2, np.float32), device=device, requires_grad=True)
    opt = SGD([a, b], lr=0.1)
    (a * 2.0).sum().backward()
    before = b.to_numpy()
    opt.step()
    np.testing.assert_allclose(b.to_numpy(), before)
    assert not np.allclose(a.to_numpy(), np.ones(2))


def test_clip_grad_norm_scales_and_returns_norm():
    w = from_numpy(np.ones((2, 2), np.float32), requires_grad=True)
    (w * 3.0).sum().backward()
    norm = clip_grad_norm_([w], max_norm=1.0)
    assert abs(norm - 6.0) < 1e-4
    np.testing.assert_allclose(w.grad.to_numpy(), np.full((2, 2), 0.5), rtol=1e-6)


def test_clip_grad_norm_noop_when_small():
    w = from_numpy(np.ones(2, np.float32), requires_grad=True)
    (w * 0.1).sum().backward()
    before = w.grad.to_numpy().copy()
    norm = clip_grad_norm_([w], max_norm=10.0)
    assert abs(norm - 0.1414) < 1e-3
    np.testing.assert_allclose(w.grad.to_numpy(), before)


def test_optimizer_rejects_empty():
    opt = SGD([], lr=0.1)
    opt.step()  # 不应抛异常