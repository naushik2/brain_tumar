# MedSAM LoRA fine-tuning scaffold.
# This module assumes you have a SAM/MedSAM model loaded and injects LoRA adapters
# into attention blocks. You must supply a checkpoint path and ensure that the library
# (segment-anything or MedSAM fork) is installed in your environment.

import torch
import torch.nn as nn
from typing import List

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(base.out_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, base.in_features))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + (x @ self.lora_B.t() @ self.lora_A.t()) * self.scaling

def inject_lora_attn(model: nn.Module, target_module_names: List[str], rank=8, alpha=16):
    for name, module in model.named_modules():
        if any(t in name for t in target_module_names) and isinstance(module, nn.Linear):
            parent = get_parent(model, name)
            attr = name.split('.')[-1]
            setattr(parent, attr, LoRALinear(module, rank=rank, alpha=alpha))

def get_parent(model: nn.Module, name: str):
    parts = name.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent
