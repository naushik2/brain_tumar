import os, time, json, math
from typing import Dict, Any
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self):
        self.sum = 0.0; self.cnt = 0
    def update(self, val, n=1):
        self.sum += float(val) * n; self.cnt += n
    @property
    def avg(self): return self.sum / max(1, self.cnt)

def make_optimizer(params, name: str, lr: float, weight_decay: float):
    if name.lower() == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif name.lower() == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)

def cosine_scheduler(optimizer, base_lr, epochs, warmup_epochs=5, min_lr=1e-6):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return min_lr / base_lr + 0.5 * (1 - min_lr / base_lr) * (1 + math.cos(math.pi * progress))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def save_checkpoint(state: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def load_checkpoint(path: str, model: nn.Module, optimizer=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("epoch", 0), ckpt.get("best", None)

def step(model, batch, criterion, device, amp=True, scaler=None):
    images, labels = batch
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    with autocast(enabled=amp):
        logits = model(images)
        loss = criterion(logits, labels)
    if scaler is not None and amp:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    return loss, logits, labels
