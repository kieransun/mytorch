import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.autograd import Adam
from mytorch.nn import CrossEntropy, DecoderLM, clip_grad_norm_

CPU = Device.cpu()
GPU = None
try:
    from mytorch.ops.cuda.backend import cuda_available

    if cuda_available():
        GPU = Device.cuda(0)
except Exception:  # pragma: no cover
    pass


def _ids(rows, cols, vocab, seed=0):
    r = np.random.RandomState(seed)
    return r.randint(0, vocab, (rows, cols)).astype(np.float32)


def test_forward_shapes_and_param_count():
    model = DecoderLM(11, 16, 2, 2, 8, dropout=0.0, device=CPU)
    ids = from_numpy(_ids(2, 5, 11))
    logits = model(ids)
    assert logits.shape == (2, 5, 11)

    # wte + wpe + 2 * (ln + qkv + out + ln + 2 ffn) + ln_f + lm_head
    names = [n for n, _ in model.named_parameters()]
    assert len(names) == len(set(names))
    assert len(list(model.parameters())) == 37


def test_position_ids_are_cached():
    model = DecoderLM(11, 16, 2, 1, 8, dropout=0.0, device=CPU)
    ids = from_numpy(_ids(1, 4, 11))
    model(ids)
    first = model._pos_cache[("cpu", 4)]
    model(ids)
    assert model._pos_cache[("cpu", 4)] is first
    assert np.allclose(first.to_numpy(), np.arange(4))


def test_rejects_too_long_sequence():
    model = DecoderLM(11, 16, 2, 1, 4, dropout=0.0, device=CPU)
    with pytest.raises(ValueError, match="max_len"):
        model(from_numpy(_ids(1, 5, 11)))


def _train(device, steps=4, lr=0.02, seed=0):
    """同一份初始权重下跑几步，返回每步 loss 与最终参数。"""
    from mytorch.nn import init as nn_init

    # 同一份初始权重：先在 CPU 上按固定种子建模型，再搬到目标 device
    nn_init.seed(1234)
    model = DecoderLM(13, 16, 2, 2, 6, dropout=0.0, device=CPU)
    if device != CPU:
        model.to(device)
    opt = Adam(model.parameters(), lr=lr)
    ce = CrossEntropy()

    ids_np = _ids(2, 5, 13, seed=seed)
    tgt_np = np.random.RandomState(seed + 1).randint(0, 13, (2 * 5,)).astype(np.float32)
    ids = from_numpy(ids_np, device=device)
    tgt = from_numpy(tgt_np, device=device)

    losses = []
    first_grads = None
    for step in range(steps):
        model.zero_grad()
        logits = model(ids)
        loss = ce(logits.reshape(2 * 5, 13), tgt)
        loss.backward()
        if step == 0:
            first_grads = {n: p.grad.to_numpy() for n, p in model.named_parameters()}
        opt.step()
        losses.append(loss.item())
    params = {n: p.to_numpy() for n, p in model.named_parameters()}
    return losses, first_grads, params


def test_cpu_training_reduces_loss():
    losses, _, _ = _train(CPU, steps=5)
    assert losses[-1] < losses[0]


@pytest.mark.skipif(GPU is None, reason="CUDA backend is not available")
def test_cuda_matches_cpu_training():
    cpu_losses, cpu_grads, _ = _train(CPU)
    gpu_losses, gpu_grads, _ = _train(GPU)

    np.testing.assert_allclose(gpu_losses, cpu_losses, rtol=1e-3, atol=1e-4)

    # 第一步的梯度是最干净的对比点（还没被 Adam 的 1/sqrt(v) 放大 float32 误差）
    for name, value in cpu_grads.items():
        np.testing.assert_allclose(
            gpu_grads[name], value, rtol=1e-3, atol=1e-5, err_msg=name
        )


@pytest.mark.skipif(GPU is None, reason="CUDA backend is not available")
def test_cuda_step_boundary_traffic():
    """一步训练只应在 loss.item() 处同步；CE 不建 one-hot。"""
    from mytorch.storage.cuda_allocator import get_cuda_allocator
    from mytorch.ops.cuda.backend import cuda_sync_count

    model = DecoderLM(13, 16, 2, 1, 6, dropout=0.0, device=GPU)
    opt = Adam(model.parameters(), lr=1e-3)
    ce = CrossEntropy()
    ids = from_numpy(_ids(2, 5, 13), device=GPU)
    tgt = from_numpy(np.random.RandomState(5).randint(0, 13, (10,)).astype(np.float32), device=GPU)

    model(ids)  # warm up / 建 context
    allocator = get_cuda_allocator(GPU)

    before_sync = cuda_sync_count()
    logits = model(ids)
    flat = logits.reshape(10, 13)

    before_alloc = allocator.stats()["alloc_calls"]
    loss = ce(flat, tgt)
    # CE 前向只分配 1 个标量（没有 one-hot 的 N×V 张量）
    assert allocator.stats()["alloc_calls"] - before_alloc == 1
    assert loss.numel == 1

    loss.backward()
    # 前向 + 反向不应产生同步
    assert cuda_sync_count() == before_sync

    value = loss.item()
    assert isinstance(value, float)
    assert cuda_sync_count() == before_sync + 1

    opt.step()
    assert cuda_sync_count() == before_sync + 1