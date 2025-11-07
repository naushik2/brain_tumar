import os, argparse, json, numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import box_convert
from src.utils.common import load_config, set_seed
from src.utils.tb import make_writer, log_metrics
from src.utils.early_stop import EarlyStopping
from src.models.lora_sam import inject_lora_by_names, mark_trainable_lora_and_decoder, count_trainable
from src.thirdparty.sam_loader import load_sam_or_medsam
from src.data.slice_prompt import SlicePromptDataset

def dice_loss_from_logits(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1,2))
    den = probs.sum(dim=(1,2)) + target.sum(dim=(1,2))
    dice = (2*inter + eps) / (den + eps)
    return 1 - dice.mean()

def prepare_image_batch(images, resize, pixel_mean, pixel_std, device):
    # images: list/tensor [B,3,H,W] in 0..1
    if isinstance(images, torch.Tensor):
        imgs = images
    else:
        imgs = torch.stack(images, 0)
    B, C, H, W = imgs.shape
    imgs = imgs * 255.0  # SAM expects 0..255
    # ResizeLongestSide to model size (e.g., 1024) and pad to square
    size = resize.target_size
    # Build batch aligned to SAM preprocessing
    out = torch.zeros((B, 3, size, size), dtype=torch.float32)
    for i in range(B):
        im = imgs[i]
        newh, neww = resize.get_preprocess_shape(H, W)
        im = F.interpolate(im.unsqueeze(0), size=(newh, neww), mode='bilinear', align_corners=False).squeeze(0)
        pad_h = size - newh; pad_w = size - neww
        out[i, :, :newh, :neww] = im
    # Normalize
    pixel_mean = torch.tensor(pixel_mean, dtype=torch.float32).view(3,1,1)
    pixel_std = torch.tensor(pixel_std, dtype=torch.float32).view(3,1,1)
    out = (out - pixel_mean) / pixel_std
    return out.to(device)

def transform_boxes(boxes, resize, orig_sizes):
    # boxes: [B,4] xyxy in original coordinate
    B = boxes.shape[0]
    new_boxes = []
    for i in range(B):
        H, W = orig_sizes[i].tolist()
        nb = resize.apply_boxes_torch(boxes[i][None], (H, W))[0]
        new_boxes.append(nb)
    return torch.stack(new_boxes, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--sam_ckpt', type=str, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load model
    model, resize, pixel_mean, pixel_std = load_sam_or_medsam(cfg.sam.arch, args.sam_ckpt or cfg.sam.ckpt_path)
    model.to(device).train()

    # Inject LoRA to attention linears
    injected = inject_lora_by_names(model, cfg.lora.target_modules, rank=cfg.lora.rank, alpha=cfg.lora.alpha)
    trainable = mark_trainable_lora_and_decoder(model)
    print(f'LoRA injected into {injected} linear layers. Trainable params ~ {trainable}')

    # Data
    train_ds = SlicePromptDataset(cfg.data.root, cfg.data.splits, mode='train', modality_idx=getattr(cfg.data, 'modality_idx', 2), image_size=getattr(cfg.data, 'image_size', 1024))
    val_ds   = SlicePromptDataset(cfg.data.root, cfg.data.splits, mode='val',   modality_idx=getattr(cfg.data, 'modality_idx', 2), image_size=getattr(cfg.data, 'image_size', 1024))
    train_dl = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, num_workers=cfg.train.num_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, num_workers=cfg.train.num_workers, pin_memory=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    def lr_lambda(e):
        if e < cfg.train.scheduler.warmup_epochs: return (e+1)/cfg.train.scheduler.warmup_epochs
        import math
        progress = (e - cfg.train.scheduler.warmup_epochs) / max(1, cfg.train.epochs - cfg.train.scheduler.warmup_epochs)
        minlr = 1e-6 / cfg.train.lr
        return minlr + 0.5*(1-minlr)*(1+math.cos(math.pi*progress))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp)

    run_dir = cfg.output_dir
    os.makedirs(run_dir, exist_ok=True)
    import yaml, shutil
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f: yaml.safe_dump(vars(cfg), f)
    shutil.copyfile(cfg.data.splits, os.path.join(run_dir, 'split.json'))
    writer = make_writer(run_dir)
    early = EarlyStopping(patience=cfg.train.early_stopping.patience, mode='max')

    best, best_path = -1.0, os.path.join(run_dir, 'best.pt')

    for epoch in range(cfg.train.epochs):
        model.train()
        total = 0.0; n = 0
        for batch in train_dl:
            images = batch['image'].to(device)      # [B,3,H,W] 0..1
            masks  = batch['mask'].to(device)       # [B,H,W] 0/1
            boxes  = batch['box'].to(device)        # [B,4]
            orig_sizes = batch['orig_hw']           # [B,2]

            # Preprocess images & boxes
            imgs_1024 = prepare_image_batch(images, resize, pixel_mean, pixel_std, device)
            boxes_1024 = transform_boxes(boxes, resize, orig_sizes).to(device)

            with torch.cuda.amp.autocast(enabled=cfg.train.amp):
                # Encode image
                img_embed = model.image_encoder(imgs_1024)
                # Encode prompts
                boxes_xyxy = boxes_1024.reshape(-1,2,2)  # SAM expects [B,2,2] corners
                sparse_embeds, dense_embeds = model.prompt_encoder(
                    points=None, boxes=boxes_xyxy, masks=None
                )
                # Decode mask (single)
                low_res_masks, iou_pred = model.mask_decoder(
                    image_embeddings=img_embed,
                    image_pe=model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeds,
                    dense_prompt_embeddings=dense_embeds,
                    multimask_output=False
                )
                # Resize mask to GT size
                # low_res_masks: [B,1,256,256] -> interpolate to H,W of each image (we assume same size in batch)
                H, W = masks.shape[-2:]
                logits = F.interpolate(low_res_masks, size=(H,W), mode='bilinear', align_corners=False).squeeze(1)

                bce = F.binary_cross_entropy_with_logits(logits, masks.float())
                dl  = dice_loss_from_logits(logits, masks.float())
                loss = cfg.loss.bce_weight * bce + cfg.loss.dice_weight * dl

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            total += float(loss.item()) * images.size(0); n += images.size(0)

        sched.step()
        train_loss = total / max(1,n)

        # Validation Dice
        model.eval()
        dices = []
        with torch.no_grad():
            for batch in val_dl:
                images = batch['image'].to(device)
                masks  = batch['mask'].to(device)
                boxes  = batch['box'].to(device)
                orig_sizes = batch['orig_hw']

                imgs_1024 = prepare_image_batch(images, resize, pixel_mean, pixel_std, device)
                boxes_1024 = transform_boxes(boxes, resize, orig_sizes).to(device)

                img_embed = model.image_encoder(imgs_1024)
                boxes_xyxy = boxes_1024.reshape(-1,2,2)
                sparse_embeds, dense_embeds = model.prompt_encoder(points=None, boxes=boxes_xyxy, masks=None)
                low_res_masks, _ = model.mask_decoder(
                    image_embeddings=img_embed,
                    image_pe=model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeds,
                    dense_prompt_embeddings=dense_embeds,
                    multimask_output=False
                )
                H, W = masks.shape[-2:]
                logits = F.interpolate(low_res_masks, size=(H,W), mode='bilinear', align_corners=False).squeeze(1)
                pred = (torch.sigmoid(logits) > 0.5).float()
                # Dice
                inter = (pred * masks).sum(dim=(1,2))
                den = pred.sum(dim=(1,2)) + masks.sum(dim=(1,2))
                dice = ((2*inter + 1e-6)/(den + 1e-6)).mean().item()
                dices.append(dice)
        val_dice = float(np.mean(dices)) if dices else 0.0

        log_metrics(writer, {'loss': train_loss}, epoch, 'train')
        log_metrics(writer, {'dice_macro': val_dice, 'lr': opt.param_groups[0]['lr']}, epoch, 'val')

        if val_dice > best:
            best = val_dice
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'best': best}, best_path)

        if early.step(val_dice): break
        print(f"[MedSAM-PEFT] Epoch {epoch+1}/{cfg.train.epochs} | train_loss={train_loss:.4f} | val_dice={val_dice:.4f} | best={best:.4f}")

    print('Finished MedSAM fine-tuning. Best Dice:', best)

if __name__ == '__main__':
    main()
