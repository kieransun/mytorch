"""GPT 风格 DecoderLM：pre-LN block + 权重不共享的 lm_head。"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..tensor import Tensor, from_numpy
from ..core.device import Device
from .attention import MultiHeadAttention
from .embedding import Embedding
from .feedforward import FeedForward
from .layernorm import LayerNorm
from .linear import Linear
from .module import Module, ModuleList


class TransformerBlock(Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        dropout: float = 0.1,
        device: Device = Device.cpu(),
    ) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(d_model, device=device)
        self.attn = MultiHeadAttention(
            d_model, n_heads, dropout=dropout, causal=True, device=device
        )
        self.ln_2 = LayerNorm(d_model, device=device)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout, device=device)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x


class DecoderLM(Module):
    """ids: (B, T) float32 整数张量 -> logits: (B, T, vocab)。"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_len: int,
        d_ff: Optional[int] = None,
        *,
        dropout: float = 0.1,
        device: Device = Device.cpu(),
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        d_ff = int(d_ff if d_ff is not None else 4 * d_model)

        self.wte = Embedding(vocab_size, d_model, device=device)
        self.wpe = Embedding(max_len, d_model, device=device)
        self.blocks = ModuleList(
            [
                TransformerBlock(d_model, n_heads, d_ff, dropout=dropout, device=device)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = LayerNorm(d_model, device=device)
        self.lm_head = Linear(d_model, vocab_size, bias=False, device=device)
        self._pos_cache = {}

    def _positions(self, length: int, device: Device) -> Tensor:
        key = (str(device), int(length))
        cached = self._pos_cache.get(key)
        if cached is None:
            if length > self.max_len:
                raise ValueError(
                    f"sequence length {length} exceeds max_len {self.max_len}"
                )
            cached = from_numpy(np.arange(length, dtype=np.float32), device=device)
            self._pos_cache[key] = cached
        return cached

    def forward(self, ids: Tensor) -> Tensor:
        if ids.ndim != 2:
            raise ValueError(f"expected ids of shape (B, T), got {ids.shape}")
        _, t = ids.shape
        pos = self._positions(t, ids.device)
        x = self.wte(ids) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def __repr__(self) -> str:
        return (
            f"DecoderLM(vocab={self.vocab_size}, d_model={self.d_model}, "
            f"blocks={len(self.blocks)}, max_len={self.max_len})"
        )


__all__ = ["DecoderLM", "TransformerBlock"]
