import os, yaml, json, random, numpy as np, torch
from types import SimpleNamespace

def load_config(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)

def set_seed(seed: int = 1337):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True  # speed

def one_hot(labels, num_classes):
    # labels: [B,H,W] or [B,D,H,W]
    shape = labels.shape
    eye = torch.eye(num_classes, device=labels.device)
    return eye[labels.view(-1)].view(*shape, num_classes).permute(0, -1, *range(1, len(shape)))
