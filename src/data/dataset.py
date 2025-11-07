import os
import json
import numpy as np
import nibabel as nib
from typing import List, Tuple, Dict, Optional

def load_nifti(path: str) -> Tuple[np.ndarray, np.ndarray]:
    img = nib.load(path)
    data = img.get_fdata(dtype=np.float32)
    return data, np.array(img.header.get_zooms(), dtype=np.float32)

def zscore_normalize(vol: np.ndarray, mask: Optional[np.ndarray]=None, eps: float=1e-6) -> np.ndarray:
    x = vol if mask is None else vol[mask > 0]
    mean = x.mean() if x.size > 0 else vol.mean()
    std = x.std() + eps if x.size > 0 else vol.std() + eps
    out = (vol - mean) / std
    return out

def stack_modalities(mod_paths: List[str], normalize: str = "zscore") -> Tuple[np.ndarray, np.ndarray]:
    vols, spacings = [], []
    for p in mod_paths:
        v, sp = load_nifti(p)
        if normalize == "zscore":
            v = zscore_normalize(v)
        vols.append(v)
        spacings.append(sp)
    vol = np.stack(vols, axis=0)  # [C, Z, Y, X]
    spacing = spacings[0]
    return vol, spacing

def load_case(modality_files: Dict[str, str], label_path: Optional[str]) -> Dict:
    mods = ["FLAIR", "T1", "T1ce", "T2"]
    mod_paths = [modality_files[m] for m in mods]
    vol, spacing = stack_modalities(mod_paths, normalize="zscore")
    case = {"image": vol, "spacing": spacing, "modalities": mods}
    if label_path is not None:
        lab, _ = load_nifti(label_path)
        case["label"] = lab.astype(np.int16)
    return case
