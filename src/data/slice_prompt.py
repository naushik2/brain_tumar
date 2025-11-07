import os, json, random, numpy as np, torch
from torch.utils.data import Dataset
import torch.nn.functional as F

class SlicePromptDataset(Dataset):
    def __init__(self, root, split_json, mode='train', modality_idx=2, image_size=1024, min_foreground_ratio=0.001):
        with open(split_json, 'r') as f:
            sp = json.load(f)
        self.ids = sp[mode]
        self.root = root
        self.mode = mode
        self.modality_idx = modality_idx
        self.image_size = image_size
        self.min_foreground_ratio = min_foreground_ratio

    def _choose_slice(self, lab):
        # Prefer slices with tumor
        if lab.ndim == 3:
            z_idxs = [i for i in range(lab.shape[0]) if (lab[i] > 0).mean() >= self.min_foreground_ratio]
            if not z_idxs:
                z_idxs = list(range(lab.shape[0]))
            return random.choice(z_idxs)
        return None

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        cid = self.ids[idx]
        x = np.load(os.path.join(self.root, 'npz', f'{cid}_img.npy'))  # [C,Z,H,W] or [C,H,W]
        y = np.load(os.path.join(self.root, 'npz', f'{cid}_lab.npy'))  # [Z,H,W] or [H,W]
        # Select slice
        if x.ndim == 4:
            z = self._choose_slice(y)
            img = x[self.modality_idx, z]  # [H,W]
            lab = y[z]
        else:
            img = x[self.modality_idx]
            lab = y
        # Normalize to 0..1
        m, M = float(img.min()), float(img.max())
        if M > m:
            img = (img - m) / (M - m)
        else:
            img = np.zeros_like(img, dtype=np.float32)
        H,W = img.shape
        # Build box prompt
        if (lab>0).any():
            ys, xs = np.where(lab>0)
            y1, y2 = int(ys.min()), int(ys.max())
            x1, x2 = int(xs.min()), int(xs.max())
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
        else:
            # tiny dummy box in the center
            cy, cx = H//2, W//2
            box = np.array([cx-5, cy-5, cx+5, cy+5], dtype=np.float32)
        # Convert to torch tensors
        img3 = np.repeat(img[None,...], 3, axis=0)  # 3-channel
        return {
            'image': torch.from_numpy(img3).float(),   # [3,H,W]
            'mask': torch.from_numpy((lab>0).astype(np.float32)),  # [H,W]
            'box': torch.from_numpy(box).float(),      # [4]
            'orig_hw': torch.tensor([H,W]).long(),
            'case_id': cid
        }
