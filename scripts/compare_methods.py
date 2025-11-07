#!/usr/bin/env python3
import os, json, argparse, numpy as np, matplotlib.pyplot as plt
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path

from src.models.unet2d import UNet2D
from src.models.unet3d import UNet3D
from src.utils.common import load_config
from src.utils.inference import sliding_window_inference_3d
from src.thirdparty.sam_loader import load_sam_or_medsam
from src.models.lora_sam import inject_lora_by_names, mark_trainable_lora_and_decoder

def pick_tumor_slice(lab, min_ratio=0.001):
    # lab: [Z,H,W] or [H,W]
    if lab.ndim == 2:
        return None
    Z = lab.shape[0]
    tumor_slices = [z for z in range(Z) if (lab[z] > 0).mean() >= min_ratio]
    if tumor_slices:
        return tumor_slices[len(tumor_slices)//2]
    return Z//2

def run_unet_case(model, vol, is3d=False, device='cuda'):
    # vol: [C,Z,H,W]
    if is3d:
        with torch.no_grad():
            pred3d = sliding_window_inference_3d(model, torch.from_numpy(vol).to(device), window_size=(128,128,128), overlap=(32,32,32), device=device, num_classes=4)
        return pred3d  # [Z,H,W] with labels 0..3
    else:
        C,Z,H,W = vol.shape
        out = np.zeros((Z,H,W), dtype=np.int16)
        with torch.no_grad():
            for z in range(Z):
                x = torch.from_numpy(vol[:,z]).unsqueeze(0).to(device)  # [1,C,H,W]
                logits = model(x)
                out[z] = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.int16)
        return out

def run_medsam_slice(model, resize, pixel_mean, pixel_std, img3, box, device='cuda'):
    # img3: [3,H,W] in 0..1, box: [4] xyxy in original coords
    img = torch.from_numpy(img3).unsqueeze(0)  # [1,3,H,W]
    H, W = img.shape[-2:]
    # preprocess
    imgs = img * 255.0
    size = resize.target_size
    newh, neww = resize.get_preprocess_shape(H, W)
    imres = F.interpolate(imgs, size=(newh,neww), mode='bilinear', align_corners=False)
    pad = torch.zeros((1,3,size,size), dtype=torch.float32)
    pad[:,:, :newh, :neww] = imres
    pixel_mean = torch.tensor(pixel_mean, dtype=torch.float32).view(1,3,1,1)
    pixel_std  = torch.tensor(pixel_std, dtype=torch.float32).view(1,3,1,1)
    pad = (pad - pixel_mean)/pixel_std
    pad = pad.to(device)

    # box
    box_t = torch.tensor(box, dtype=torch.float32)
    nb = resize.apply_boxes_torch(box_t[None], (H,W)).to(device)  # [1,4]
    boxes_xyxy = nb.view(1,2,2)

    with torch.no_grad():
        img_embed = model.image_encoder(pad)
        sparse_embeds, dense_embeds = model.prompt_encoder(points=None, boxes=boxes_xyxy, masks=None)
        low_res_masks, _ = model.mask_decoder(
            image_embeddings=img_embed,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeds,
            dense_prompt_embeddings=dense_embeds,
            multimask_output=False
        )
        logits = F.interpolate(low_res_masks, size=(H,W), mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
        pred = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()
    return pred  # [H,W] 0/1

def dice_bin(a,b,eps=1e-6):
    inter = (a*b).sum()
    den = a.sum() + b.sum()
    return float((2*inter + eps)/(den + eps))

def overlay(ax, img, mask=None, title=''):
    ax.imshow(img, cmap='gray')
    if mask is not None:
        ax.imshow(mask, alpha=0.5)
    ax.set_title(title); ax.axis('off')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unet_run', required=True, help='Path to outputs/unet*_run')
    ap.add_argument('--sam_run', required=True, help='Path to outputs/medsam_lora_run')
    ap.add_argument('--data_root', default='./data/Task01_BrainTumour')
    ap.add_argument('--splits', default='./splits/split_0.json')
    ap.add_argument('--mode', default='test', choices=['train','val','test'])
    ap.add_argument('--out_dir', default='assets/comparison')
    ap.add_argument('--num_cases', type=int, default=20)
    ap.add_argument('--modality_idx', type=int, default=2) # T1ce
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load splits
    with open(args.splits,'r') as f:
        sp = json.load(f)
    case_ids = sp.get(args.mode, [])
    if args.num_cases > 0:
        case_ids = case_ids[:args.num_cases]

    # Load U-Net
    ucfg = load_config(os.path.join(args.unet_run, 'config.yaml'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    is3d = hasattr(ucfg.data, 'patch_size')
    if is3d:
        unet = UNet3D(ucfg.model.in_channels, ucfg.model.base_channels, ucfg.model.depth, ucfg.model.out_classes, ucfg.model.dropout)
    else:
        unet = UNet2D(ucfg.model.in_channels, ucfg.model.base_channels, ucfg.model.depth, ucfg.model.out_classes, ucfg.model.dropout)
    ckpt_u = torch.load(os.path.join(args.unet_run,'best.pt'), map_location='cpu')
    unet.load_state_dict(ckpt_u['model']); unet.to(device).eval()

    # Load MedSAM
    scfg = load_config(os.path.join(args.sam_run, 'config.yaml'))
    model, resize, pixel_mean, pixel_std = load_sam_or_medsam(scfg.sam.arch, scfg.sam.ckpt_path)
    # Inject LoRA & load finetuned weights
    from src.models.lora_sam import inject_lora_by_names
    inject_lora_by_names(model, scfg.lora.target_modules, rank=scfg.lora.rank, alpha=scfg.lora.alpha)
    ckpt_s = torch.load(os.path.join(args.sam_run,'best.pt'), map_location='cpu')
    model.load_state_dict(ckpt_s['model'], strict=False)
    model.to(device).eval()

    rows = [['case_id','dice_unet_slice','dice_medsam_slice']]
    diffs = []

    for cid in case_ids:
        vol = np.load(os.path.join(args.data_root,'npz',f'{cid}_img.npy'))    # [C,Z,H,W]
        lab = np.load(os.path.join(args.data_root,'npz',f'{cid}_lab.npy'))    # [Z,H,W]
        z = pick_tumor_slice(lab)
        img2d = vol[args.modality_idx, z] if vol.ndim==4 else vol[args.modality_idx]
        gt2d  = (lab[z] if lab.ndim==3 else lab) > 0

        # U-Net prediction (take slice z from 3D or run slice for 2D)
        pred3d = run_unet_case(unet, vol, is3d=is3d, device=device)     # [Z,H,W]
        unet2d = (pred3d[z] > 0).astype(np.float32)

        # MedSAM prediction on same slice with GT-derived box
        if gt2d.any():
            ys, xs = np.where(gt2d)
            box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
        else:
            h,w = gt2d.shape; box = np.array([w//2-5,h//2-5,w//2+5,h//2+5], dtype=np.float32)
        img3 = np.repeat((img2d - img2d.min())/(img2d.ptp()+1e-6)[None,...], 3, axis=0)
        ms2d = run_medsam_slice(model, resize, pixel_mean, pixel_std, img3, box, device=device).astype(np.float32)

        d_unet = dice_bin(unet2d, gt2d.astype(np.float32))
        d_sam  = dice_bin(ms2d,  gt2d.astype(np.float32))
        rows.append([cid, d_unet, d_sam])
        diffs.append((cid, d_sam - d_unet))

        # Save overlay
        fig = plt.figure(figsize=(10,8))
        ax = fig.add_subplot(2,2,1); overlay(ax, img2d, None, 'Image')
        ax = fig.add_subplot(2,2,2); overlay(ax, img2d, unet2d, f'U-Net (Dice {d_unet:.3f})')
        ax = fig.add_subplot(2,2,3); overlay(ax, img2d, ms2d, f'MedSAM (Dice {d_sam:.3f})')
        ax = fig.add_subplot(2,2,4); overlay(ax, img2d, gt2d, 'Ground Truth')
        fig.suptitle(f'Case {cid} — Slice z={z}', y=0.98)
        fig.tight_layout(rect=[0,0,1,0.96])
        outp = os.path.join(args.out_dir, f'{cid}_compare.png')
        fig.savefig(outp, dpi=220); plt.close(fig)

        # Save masks
        np.save(os.path.join(args.out_dir, f'{cid}_unet_slice.npy'), unet2d)
        np.save(os.path.join(args.out_dir, f'{cid}_medsam_slice.npy'), ms2d)
        np.save(os.path.join(args.out_dir, f'{cid}_gt_slice.npy'), gt2d.astype(np.uint8))

    # Write CSV
    import csv, numpy as np
    csv_path = os.path.join(args.out_dir, 'comparison_table.csv')
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerows(rows)

    # Summary JSON
    du = [float(r[1]) for r in rows[1:]]
    ds = [float(r[2]) for r in rows[1:]]
    summ = {'n_cases': len(du),
            'unet_mean_dice': float(np.mean(du)) if du else 0.0,
            'medsam_mean_dice': float(np.mean(ds)) if ds else 0.0,
            'delta_mean': float((np.mean(ds)-np.mean(du)) if du else 0.0)}
    with open(os.path.join(args.out_dir, 'summary.json'),'w') as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))

if __name__ == '__main__':
    main()
