"""Quantization-aware training by fake quantisation with a straight-through gradient.

The rule is exactly the one `export.py` applies when writing the shipped file (symmetric, one scale per
output row, scale = max|w| / qmax), so a model trained with it computes during training what the
harness will compute after export.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


def fake_quant(w: torch.Tensor, qmax) -> torch.Tensor:
    """Round to the grid (per last-dimension row); gradients pass straight through. qmax may broadcast; 0 = off."""
    q = torch.as_tensor(qmax, dtype=w.dtype, device=w.device)
    safe = q.clamp(min=1)
    scale = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / safe
    wq = torch.round(w / scale).clamp(-safe, safe) * scale
    return torch.where(q > 0, w + (wq - w).detach(), w)


class FakeQuant(nn.Module):
    def __init__(self, bits: int):
        super().__init__()
        self.qmax = 2 ** (bits - 1) - 1

    def forward(self, w):
        return fake_quant(w, self.qmax)


def _targets(model: nn.Module):
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            yield mod


def enable(model: nn.Module, bits: int) -> None:
    for mod in _targets(model):
        if not parametrize.is_parametrized(mod, "weight"):
            parametrize.register_parametrization(mod, "weight", FakeQuant(bits), unsafe=True)


def disable(model: nn.Module) -> None:
    """Remove fake quantisation, keeping the underlying float weights (export re-applies the same rounding)."""
    for mod in _targets(model):
        if parametrize.is_parametrized(mod, "weight"):
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=False)
