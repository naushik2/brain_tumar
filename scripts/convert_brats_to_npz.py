#!/usr/bin/env python3
import os, argparse, json, numpy as np
from pathlib import Path
from src.data.brats import find_cases, load_case_nifti, zscore_channelwise

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--msd_root', required=True)
    ap.add_argument('--out_root', default='./data/Task01_BrainTumour')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--fold_id', type=int, default=0)
    args = ap.parse_args()

    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    npz_dir = Path(args.out_root) / 'npz'
    npz_dir.mkdir(parents=True, exist_ok=True)

    all_cases = find_cases(args.msd_root)
    # simple split
    n = len(all_cases)
    n_tr = int(0.8*n); n_val = int(0.1*n)
    split = {
        'train': all_cases[:n_tr],
        'val':   all_cases[n_tr:n_tr+n_val],
        'test':  all_cases[n_tr+n_val:]
    }
    with open('splits/split_0.json','w') as f:
        json.dump(split, f, indent=2)

    for cid in all_cases:
        vol, lab, spacing = load_case_nifti(args.msd_root, cid)
        vol = zscore_channelwise(vol)  # [C,Z,Y,X]
        # Save middle slice stack as 2D baseline (fast) and keep 3D in same file for 3D config
        # Here we keep full arrays; training scripts decide usage.
        np.save(npz_dir / f'{cid}_img.npy', vol.astype('float32'))
        np.save(npz_dir / f'{cid}_lab.npy', lab.astype('int16'))
        np.save(npz_dir / f'{cid}_spacing.npy', np.asarray(spacing, dtype='float32'))

    print('Converted', len(all_cases), 'cases to NPZ at', npz_dir)

if __name__ == '__main__':
    main()
