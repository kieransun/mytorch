"""S1 测试共用的小模型 / batch / loss。"""

from __future__ import annotations

import numpy as np

import mytorch as mt
from mytorch.core.device import Device
from mytorch.nn import init as nn_init
from mytorch.nn.loss import CrossEntropy
from mytorch.nn.transformer import DecoderLM


def make_model(
    *,
    dropout: float = 0.0,
    seed: int = 123,
    vocab: int = 32,
    d_model: int = 16,
    n_heads: int = 2,
    n_layers: int = 1,
    max_len: int = 9,
    d_ff: int = 32,
) -> DecoderLM:
    nn_init.seed(seed)
    return DecoderLM(
        vocab,
        d_model,
        n_heads,
        n_layers,
        max_len,
        d_ff=d_ff,
        dropout=dropout,
        device=Device.cpu(),
    )


def make_batch(b: int = 2, t: int = 8, seed: int = 0):
    rng = np.random.RandomState(seed)
    ids = rng.randint(0, 32, size=(b, t)).astype(np.float32)
    labels = rng.randint(0, 32, size=(b * t,)).astype(np.float32)
    weights = np.ones((b * t,), dtype=np.float32)
    return tuple(mt.from_numpy(x) for x in (ids, labels, weights))


def make_loss_fn():
    ce = CrossEntropy()

    def loss_fn(model, batch):
        inputs, labels, weights = batch
        logits = model(inputs)
        return ce(logits.reshape(-1, model.vocab_size), labels, weights)

    return loss_fn
