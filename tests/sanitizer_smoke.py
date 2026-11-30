"""sanitizer 冒烟：覆盖全部 CUDA kernel，供 compute-sanitizer 使用。

    compute-sanitizer --tool memcheck python tests/sanitizer_smoke.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mytorch as mt
from mytorch import Device
from mytorch.autograd import Adam, SGD
from mytorch.nn import (
    CrossEntropy,
    DecoderLM,
    Dropout,
    Embedding,
    LayerNorm,
    MultiHeadAttention,
    clip_grad_norm_,
)
from mytorch.ops.cuda.backend import cuda_available


def main() -> int:
    if not cuda_available():
        print("CUDA backend is not available; nothing to sanitize")
        return 0

    gpu = Device.cuda(0)
    rng = np.random.RandomState(0)
    mt.nn.init.seed(0)

    x = mt.from_numpy(
        rng.uniform(-1.5, 1.5, (7, 9)).astype(np.float32), device=gpu, requires_grad=True
    )
    y = mt.from_numpy(
        rng.uniform(0.5, 1.5, (7, 9)).astype(np.float32), device=gpu, requires_grad=True
    )
    (((x * y + x - y) / (y * y + 1.0)) ** 2).relu().exp().log().tanh().sigmoid().gelu().sum().backward()
    x.permute(1, 0)[1:5, ::2].relu().sum().backward()
    for dim in (0, 1):
        x.sum(dim).sum().backward()
    x.sum().backward()
    x.argmax().to_numpy()
    (x == y).to_numpy()
    (x != y).to_numpy()

    a2 = mt.from_numpy(rng.randn(7, 9).astype(np.float32), device=gpu, requires_grad=True)
    b2 = mt.from_numpy(rng.randn(9, 11).astype(np.float32), device=gpu, requires_grad=True)
    (a2 @ b2).sum().backward()
    a3 = mt.from_numpy(rng.randn(2, 4, 5).astype(np.float32), device=gpu, requires_grad=True)
    b3 = mt.from_numpy(rng.randn(2, 5, 6).astype(np.float32), device=gpu, requires_grad=True)
    (a3 @ b3).sum().backward()
    b2d = mt.from_numpy(rng.randn(5, 6).astype(np.float32), device=gpu, requires_grad=True)
    (a3 @ b2d).sum().backward()

    ln = LayerNorm(9, device=gpu)
    ln(
        mt.from_numpy(rng.randn(5, 9).astype(np.float32), device=gpu, requires_grad=True)
    ).sum().backward()

    attn = MultiHeadAttention(8, 2, dropout=0.0, device=gpu)
    attn.eval()
    attn(
        mt.from_numpy(rng.randn(2, 5, 8).astype(np.float32), device=gpu, requires_grad=True)
    ).sum().backward()

    drop = Dropout(0.3).train()
    drop(
        mt.from_numpy(np.ones((3, 7), np.float32), device=gpu, requires_grad=True)
    ).sum().backward()

    emb = Embedding(11, 6, device=gpu)
    emb(mt.from_numpy(np.array([[0, 3, 10], [2, 2, 1]], np.float32), device=gpu)).sum().backward()

    ce = CrossEntropy()
    logits = mt.from_numpy(rng.randn(6, 13).astype(np.float32), device=gpu, requires_grad=True)
    ce(logits, mt.from_numpy(np.array([0, 12, 3, 3, 7, 1], np.float32), device=gpu)).backward()

    w = mt.from_numpy(rng.randn(4, 4).astype(np.float32), device=gpu, requires_grad=True)
    adam, sgd = Adam([w], lr=1e-3), SGD([w], lr=1e-2, momentum=0.9)
    for _ in range(2):
        w.zero_grad_()
        (w * w).sum().backward()
        adam.step()
        sgd.step()
    clip_grad_norm_([w], 1.0)

    model = DecoderLM(17, 16, 2, 2, 8, dropout=0.1, device=gpu)
    model.train()
    ids = mt.from_numpy(rng.randint(0, 17, (2, 6)).astype(np.float32), device=gpu)
    tgt = mt.from_numpy(rng.randint(0, 17, (12,)).astype(np.float32), device=gpu)
    opt = Adam(model.parameters(), lr=1e-3)
    model.zero_grad()
    ce(model(ids).reshape(12, 17), tgt).backward()
    opt.step()

    for t in (x, y, a2, b2, a3, b3, logits, w):
        if t.grad is not None:
            t.grad.to_numpy()

    print("sanitizer smoke: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())