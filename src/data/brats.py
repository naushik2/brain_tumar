import os, glob, json, numpy as np, nibabel as nib
from typing import Dict, List, Tuple

MODS = ('FLAIR','T1','T1ce','T2')

def find_cases(msd_root: str, split_json: str=None, mode: str='train') -> List[str]:
    if split_json is None:
        # Fallback: list by files in imagesTr
        ims = sorted(glob.glob(os.path.join(msd_root, 'imagesTr', '*.nii*')))
        # Each case may be stacked modalities or per-mod file. We'll parse by stem before first underscore.
        ids = sorted({ os.path.basename(p).split('.')[0].split('_')[0] for p in ims })
        return ids
    with open(split_json, 'r') as f:
        sp = json.load(f)
    return sp[mode]

def load_case_nifti(msd_root: str, case_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a BraTS/MSD case.
    Returns:
      vol: float32 [C,Z,Y,X] (C=4 mods)
      lab: int16 [Z,Y,X]      (labels 0..3 with BraTS mapping)
      spacing: float32[3]
    The function supports two common layouts:
    1) Stacked modalities per file (C in header dim 3) — less common for MSD.
    2) Separate files per modality: caseid_*_FLAIR.nii.gz, etc.
    """
    # Try per-modality pattern first
    def modpath(m):
        # common patterns
        cand = [
            os.path.join(msd_root, 'imagesTr', f'{case_id}_{m}.nii.gz'),
            os.path.join(msd_root, 'imagesTr', f'{case_id}_{m}.nii'),
            os.path.join(msd_root, 'imagesTr', f'{case_id}_{m.lower()}.nii.gz'),
        ]
        for c in cand:
            if os.path.exists(c): return c
        return None

    imgs = []
    spacing = None
    for m in MODS:
        p = modpath(m)
        if p is None:
            # Fallback: single 4D file? Try imagesTr/<caseid>.nii.gz
            p4d = os.path.join(msd_root, 'imagesTr', f'{case_id}.nii.gz')
            if os.path.exists(p4d):
                img = nib.load(p4d); data = img.get_fdata(dtype=np.float32)
                if data.ndim == 4 and data.shape[3] == 4:
                    data = np.moveaxis(data, -1, 0)  # [C,Z,Y,X]
                    spacing = np.array(img.header.get_zooms()[:3], dtype=np.float32)
                    # labels
                    lp = os.path.join(msd_root, 'labelsTr', f'{case_id}.nii.gz')
                    lab = nib.load(lp).get_fdata(dtype=np.float32).astype(np.int16)
                    return data, lab, spacing
            raise FileNotFoundError(f'Modality {m} for {case_id} not found')
        img = nib.load(p); data = img.get_fdata(dtype=np.float32)
        if spacing is None: spacing = np.array(img.header.get_zooms()[:3], dtype=np.float32)
        imgs.append(data)
    vol = np.stack(imgs, axis=0)  # [C,Z,Y,X]

    # Label
    lp = os.path.join(msd_root, 'labelsTr', f'{case_id}.nii.gz')
    if not os.path.exists(lp): lp = os.path.join(msd_root, 'labelsTr', f'{case_id}.nii')
    lab = nib.load(lp).get_fdata(dtype=np.float32).astype(np.int16)
    return vol, lab, spacing

def zscore_channelwise(x: np.ndarray, eps=1e-6) -> np.ndarray:
    x = x.copy()
    C = x.shape[0]
    for c in range(C):
        mu = x[c].mean()
        sd = x[c].std() + eps
        x[c] = (x[c] - mu) / sd
    return x
