import os, json, argparse, numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from monai.data import CacheDataset
from monai.transforms import EnsureChannelFirst, Compose
from src.utils.common import load_config, set_seed, one_hot
from src.utils.tb import make_writer, log_metrics
from src.utils.early_stop import EarlyStopping
from src.metrics.hd95 import hd95
from src.models.unet2d import UNet2D
from src.models.unet3d import UNet3D

def dice_macro_np(pred, gt):
    d = []
    for c in [1,2,3]:
        inter = ((pred==c) & (gt==c)).sum()
        union = (pred==c).sum() + (gt==c).sum()
        d.append((2*inter + 1e-6)/(union + 1e-6))
    return float(np.mean(d))

class NPZDataset(Dataset):
    def __init__(self, root, split_json, mode='train'):
        with open(split_json,'r') as f:
            sp = json.load(f)
        self.ids = sp[mode]
        self.root = root
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        cid = self.ids[i]
        x = np.load(os.path.join(self.root, 'npz', f'{cid}_img.npy'))  # [C,H,W] or [C,Z,H,W]
        y = np.load(os.path.join(self.root, 'npz', f'{cid}_lab.npy'))
        return torch.from_numpy(x).float(), torch.from_numpy(y).long()

def make_loss(num_classes, dice_w=1.0, ce_w=1.0):
    def soft_dice(logits, target_onehot, eps=1e-5):
        probs = torch.softmax(logits, dim=1)
        dims = tuple(range(2, probs.ndim))
        inter = (probs * target_onehot).sum(dim=dims)
        den = (probs + target_onehot).sum(dim=dims)
        dice = (2*inter + eps) / (den + eps)
        return 1 - dice.mean()
    def loss(logits, labels):
        ce = F.cross_entropy(logits, labels)
        oh = one_hot(labels, num_classes=num_classes).permute(0,1,*range(2,labels.ndim+2))
        d = soft_dice(logits, oh)
        return dice_w*d + ce_w*ce
    return loss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Data
    train_ds = NPZDataset(cfg.data.root, cfg.data.splits, mode='train')
    val_ds   = NPZDataset(cfg.data.root, cfg.data.splits, mode='val')
    train_dl = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, num_workers=cfg.train.num_workers, pin_memory=True)
    val_dl   = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=cfg.train.num_workers, pin_memory=True)

    # Model
    if hasattr(cfg.data, 'patch_size'):
        model = UNet3D(cfg.model.in_channels, cfg.model.base_channels, cfg.model.depth, cfg.model.out_classes, cfg.model.dropout)
    else:
        model = UNet2D(cfg.model.in_channels, cfg.model.base_channels, cfg.model.depth, cfg.model.out_classes, cfg.model.dropout)
    model.to(device)

    # Optimizer + scheduler (cosine)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    def lr_lambda(e):
        if e < cfg.train.scheduler.warmup_epochs: return (e+1)/cfg.train.scheduler.warmup_epochs
        import math
        progress = (e - cfg.train.scheduler.warmup_epochs) / max(1, cfg.train.epochs - cfg.train.scheduler.warmup_epochs)
        minlr = 1e-6 / cfg.train.lr
        return minlr + 0.5*(1-minlr)*(1+math.cos(math.pi*progress))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Loss, AMP, logging
    criterion = make_loss(cfg.model.out_classes, cfg.loss.dice_weight, cfg.loss.ce_weight)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp)
    os.makedirs(cfg.output_dir, exist_ok=True)
    writer = make_writer(cfg.output_dir)
    early = EarlyStopping(patience=cfg.train.early_stopping.patience, mode='max')
    best, best_path = -1.0, os.path.join(cfg.output_dir, 'best.pt')

    # Save a copy of config/split used
    import shutil, yaml
    with open(os.path.join(cfg.output_dir, 'config.yaml'), 'w') as f: yaml.safe_dump(vars(cfg), f)
    shutil.copyfile(cfg.data.splits, os.path.join(cfg.output_dir, 'split.json'))

    for epoch in range(cfg.train.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.train.amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += float(loss.item()) * x.size(0); n += x.size(0)
        sched.step()
        train_loss = tot / max(1,n)

        # Val
        model.eval()
        dices = []
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                pred = torch.argmax(logits, dim=1).cpu().numpy()
                gt = y.cpu().numpy()
                dices.append(dice_macro_np(pred, gt))
        val_dice = float(np.mean(dices)) if dices else 0.0

        log_metrics(writer, {'loss': train_loss}, epoch, 'train')
        log_metrics(writer, {'dice_macro': val_dice, 'lr': opt.param_groups[0]['lr']}, epoch, 'val')

        if val_dice > best:
            best = val_dice
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'best': best}, best_path)

        if early.step(val_dice):
            break

        print(f"Epoch {epoch+1}/{cfg.train.epochs} | train_loss={train_loss:.4f} | val_dice={val_dice:.4f} | best={best:.4f}")

    print('Training finished. Best Dice:', best)

if __name__ == '__main__':
    main()
