"""Minimal LoRA for decoder-only Hugging Face models (no peft dependency).

``add_lora`` replaces the attention and MLP projections of every layer with ``LoRALinear``. The base weights are
frozen; only the low-rank A and B matrices (float32) train. ``lora_disabled(model)`` switches the adapters off, which
gives the frozen base model for the KL reference without a second copy in memory.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.enabled = True
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = (x.to(torch.float32) @ self.lora_A.t()) @ self.lora_B.t()
        return out + (delta * self.scale).to(out.dtype)


def add_lora(model: nn.Module, r: int, alpha: float, targets: tuple[str, ...] = TARGETS) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r, alpha))
                replaced.append(f"{name}.{child_name}")
    if not replaced:
        raise RuntimeError("no target modules found for LoRA")
    return [p for n, p in model.named_parameters() if "lora_" in n]


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    expected = {n for n in params if "lora_" in n}
    if expected != set(state):
        raise RuntimeError(f"LoRA state does not match the model ({len(expected - set(state))} missing)")
    with torch.no_grad():
        for n, t in state.items():
            params[n].copy_(t.to(params[n].device))


@contextmanager
def lora_disabled(model: nn.Module):
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in mods:
        m.enabled = False
    try:
        yield
    finally:
        for m in mods:
            m.enabled = True
