#!/usr/bin/env python3
import os, argparse, glob, numpy as np, matplotlib.pyplot as plt

def overlay(img, mask, alpha=0.4):
    plt.imshow(img, cmap='gray')
    plt.imshow(mask, alpha=alpha)
    plt.axis('off')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--out_dir', default='assets/figures')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pred_files = sorted(glob.glob(os.path.join(args.run_dir, 'preds', '*_pred.npy')))
    for pf in pred_files[:20]:
        case = os.path.basename(pf).replace('_pred.npy','')
        # use cached first modality slice for quick overlays
        img = np.load(os.path.join(args.run_dir, '..','..','data','Task01_BrainTumour','npz', f'{case}_img.npy'))[0]
        lab = np.load(os.path.join(args.run_dir, '..','..','data','Task01_BrainTumour','npz', f'{case}_lab.npy'))
        pred = np.load(pf)
        z = img.shape[0]//2 if img.ndim==3 else 0
        img2d = img if img.ndim==2 else img[z]
        lab2d = lab if lab.ndim==2 else lab[z]
        pred2d = pred if pred.ndim==2 else pred[z]

        plt.figure(figsize=(9,3))
        plt.subplot(1,3,1); plt.imshow(img2d, cmap='gray'); plt.title('Image'); plt.axis('off')
        plt.subplot(1,3,2); overlay(img2d, pred2d); plt.title('Prediction')
        plt.subplot(1,3,3); overlay(img2d, lab2d); plt.title('Ground Truth')
        plt.tight_layout()
        outp = os.path.join(args.out_dir, f'{case}_overlay.png')
        plt.savefig(outp, dpi=200); plt.close()
    print('Saved overlays to', args.out_dir)

if __name__ == '__main__':
    main()
