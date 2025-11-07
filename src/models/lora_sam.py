import torch
import torch.nn as nn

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

def get_parent(model: nn.Module, name: str):
    parts = name.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent

def inject_lora_by_names(model: nn.Module, name_substrings, rank=8, alpha=16):
    count = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(s in name for s in name_substrings):
            parent = get_parent(model, name)
            attr = name.split('.')[-1]
            setattr(parent, attr, LoRALinear(mod, rank=rank, alpha=alpha))
            count += 1
    return count

def mark_trainable_lora_and_decoder(model: nn.Module):
    trainable = 0
    for n, p in model.named_parameters():
        if "lora_" in n or "mask_decoder" in n:  # train adapters + mask decoder
            p.requires_grad = True
            trainable += p.numel()
        else:
            p.requires_grad = False
    return trainable

def count_trainable(model: nn.Module):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
