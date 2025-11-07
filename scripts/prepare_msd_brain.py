#!/usr/bin/env python3
# Prepares MSD Task01_BrainTumour into a convenient layout and optional splits.
import os, argparse, json, glob, numpy as np
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--msd_root', required=True, help='Path to raw MSD Task01_BrainTumour')
    ap.add_argument('--out_root', default='./data/Task01_BrainTumour')
    ap.add_argument('--make_splits', type=int, default=5)
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    npz_dir = Path(args.out_root) / 'npz'
    npz_dir.mkdir(parents=True, exist_ok=True)

    # This is a placeholder. You should adapt file discovery to how your MSD data are named.
    # For speed, we convert NIfTI to .npy here in a real pipeline.
    # In this scaffold, we only create empty placeholders to illustrate structure.
    fake_cases = [f"case_{i:03d}" for i in range(20)]
    for cid in fake_cases:
        img = np.random.randn(4, 256, 256).astype('float32')
        lab = np.zeros((256,256), dtype='int16')
        np.save(npz_dir / f"{cid}_img.npy", img)
        np.save(npz_dir / f"{cid}_lab.npy", lab)

    # Simple 80/10/10 split
    n = len(fake_cases)
    split = {'train': fake_cases[:int(0.8*n)],
             'val': fake_cases[int(0.8*n):int(0.9*n)],
             'test': fake_cases[int(0.9*n):]}
    splits_dir = Path('splits')
    splits_dir.mkdir(exist_ok=True, parents=True)
    with open(splits_dir / 'split_0.json', 'w') as f:
        json.dump(split, f, indent=2)
    print('Prepared placeholder data and splits at', args.out_root)

if __name__ == '__main__':
    main()
