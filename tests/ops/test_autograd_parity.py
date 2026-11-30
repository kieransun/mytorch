import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.ops.cuda.backend import cuda_available

pytestmark = pytest.mark.skipif(
    not cuda_available(), reason="CUDA backend is not available"
)

CPU = Device.cpu()
CUDA = Device.cuda(0)
rng = np.random.RandomState(13)


def _pair(shape, requires_grad=True):
    arr = rng.uniform(-1.2, 1.2, size=shape).astype(np.float32)
    return (
        from_numpy(arr, requires_grad=requires_grad),
        from_numpy(arr, device=CUDA, requires_grad=requires_grad),
    )


CASES = [
    ("add_bcast", lambda a, b=None: a + b, [(2, 1), (1, 3)]),
    ("sub", lambda a, b=None: a - b, [(2, 3), (2, 3)]),
    ("mul", lambda a, b=None: a * b, [(2, 3), (3,)]),
    ("div", lambda a, b=None: a / b, [(2, 3), (2, 3)]),
    ("scalar_sub", lambda a, b=None: a - 2.5, [(2, 3)]),
    ("scalar_mul", lambda a, b=None: a * 3.0, [(2, 3)]),
    ("rdiv", lambda a, b=None: 2.0 / (a * a + 1.0), [(2, 3)]),
    ("neg", lambda a, b=None: -a, [(2, 3)]),
    ("relu", lambda a, b=None: a.relu(), [(4, 5)]),
    ("exp", lambda a, b=None: a.exp(), [(4, 5)]),
    ("log", lambda a, b=None: (a * a + 0.1).log(), [(4, 5)]),
    ("tanh", lambda a, b=None: a.tanh(), [(4, 5)]),
    ("sigmoid", lambda a, b=None: a.sigmoid(), [(4, 5)]),
    ("pow", lambda a, b=None: a**3, [(5,)]),
    ("sum_all", lambda a, b=None: a.sum(), [(2, 3)]),
    ("sum_dim0", lambda a, b=None: a.sum(0), [(2, 3)]),
    ("sum_dim1_keep", lambda a, b=None: a.sum(1, keepdim=True), [(2, 3)]),
    ("sum_3d_mid", lambda a, b=None: a.sum(1), [(2, 3, 4)]),
    ("permute", lambda a, b=None: a.permute(1, 0), [(2, 3)]),
    ("permute3", lambda a, b=None: a.permute(2, 0, 1), [(2, 3, 4)]),
    ("reshape", lambda a, b=None: a.reshape(3, 2), [(2, 3)]),
    ("slice", lambda a, b=None: a[1:, ::2], [(3, 4)]),
    ("matmul", lambda a, b=None: a @ b, [(2, 3), (3, 4)]),
    ("mlp", lambda a, b=None: ((a @ b).relu() * 2.0).sum(1), [(4, 3), (3, 5)]),
    ("diamond", lambda a, b=None: (a + a) * a, [(2, 3)]),
]


@pytest.mark.parametrize("name,build,shapes", CASES)
def test_forward_and_backward_match_cpu(name, build, shapes):
    pairs = [_pair(s) for s in shapes]
    cpu = [p[0] for p in pairs]
    gpu = [p[1] for p in pairs]

    out_cpu = build(*cpu)
    out_gpu = build(*gpu)
    assert out_cpu.shape == out_gpu.shape
    np.testing.assert_allclose(
        out_gpu.to_numpy(), out_cpu.to_numpy(), rtol=1e-4, atol=1e-4
    )

    grad_np = rng.uniform(-1, 1, size=out_cpu.shape).astype(np.float32)
    out_cpu.backward(from_numpy(grad_np))
    out_gpu.backward(from_numpy(grad_np, device=CUDA))

    for i, (c, g) in enumerate(zip(cpu, gpu)):
        if c.grad is None and g.grad is None:
            continue
        assert c.grad is not None and g.grad is not None, f"{name} grad{i} missing"
        np.testing.assert_allclose(
            g.grad.to_numpy(),
            c.grad.to_numpy(),
            rtol=1e-3,
            atol=1e-4,
            err_msg=f"{name} grad{i}",
        )


def test_mlp_training_matches_cpu():
    x_np = rng.randn(16, 5).astype(np.float32)
    y_np = rng.randn(16, 3).astype(np.float32)
    init = [
        (rng.randn(5, 8) * 0.1).astype(np.float32),
        np.zeros(8, np.float32),
        (rng.randn(8, 3) * 0.1).astype(np.float32),
    ]

    def run(device, steps=3, lr=0.1):
        x = from_numpy(x_np, device=device)
        y = from_numpy(y_np, device=device)
        params = [
            from_numpy(w.copy(), device=device, requires_grad=True) for w in init
        ]
        losses = []
        for _ in range(steps):
            w1, b1, w2 = params
            h = (x @ w1 + b1).relu()
            loss = (((h @ w2) - y) ** 2).sum() * (1.0 / x_np.shape[0])
            for p in params:
                p.zero_grad_()
            loss.backward()
            losses.append(loss.item())
            updated = [p.to_numpy() - lr * p.grad.to_numpy() for p in params]
            params = [
                from_numpy(a.astype(np.float32), device=device, requires_grad=True)
                for a in updated
            ]
        return losses

    cpu_losses = run(CPU)
    gpu_losses = run(CUDA)
    np.testing.assert_allclose(gpu_losses, cpu_losses, rtol=1e-4, atol=1e-5)


def test_comparison_ops_match_cpu():
    a_cpu, a_gpu = _pair((3, 4), requires_grad=False)
    np.testing.assert_allclose(
        (a_gpu == 0.5).to_numpy(), (a_cpu == 0.5).to_numpy()
    )
    np.testing.assert_allclose(
        (a_gpu != 0.5).to_numpy(), (a_cpu != 0.5).to_numpy()
    )


def test_device_transfer_roundtrip():
    arr = rng.randn(3, 4).astype(np.float32)
    t = from_numpy(arr, requires_grad=True)
    g = t.to(CUDA)
    np.testing.assert_allclose(g.to_numpy(), arr)
    np.testing.assert_allclose(g.to("cpu").to_numpy(), arr)


def test_to_numpy_handles_non_contiguous():
    arr = rng.randn(3, 4).astype(np.float32)
    t = from_numpy(arr, device=CUDA)
    np.testing.assert_allclose(t.permute(1, 0).to_numpy(), arr.T)
    np.testing.assert_allclose(t[1:, ::2].to_numpy(), arr[1:, ::2])