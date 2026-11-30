"""FeedForward：Linear -> GELU -> Dropout -> Linear。"""

from __future__ import annotations

from ..tensor import Tensor
from ..core.device import Device
from .dropout import Dropout
from .linear import Linear
from .module import Module


class FeedForward(Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        dropout: float = 0.1,
        device: Device = Device.cpu(),
    ) -> None:
        super().__init__()
        self.fc_in = Linear(d_model, d_ff, device=device)
        self.fc_out = Linear(d_ff, d_model, device=device)
        self.dropout = Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.fc_out(self.fc_in(x).gelu()))


__all__ = ["FeedForward"]
