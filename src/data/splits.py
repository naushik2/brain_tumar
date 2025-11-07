import os, json, random, glob
from typing import List
def make_kfold_splits(image_dir: str, k: int = 5, seed: int = 1337, out_path: str = "./splits/split_0.json"):
    cases = sorted(set([os.path.basename(f).split('_')[0] for f in glob.glob(os.path.join(image_dir, "*.nii*"))]))
    random.Random(seed).shuffle(cases)
    fold = {"train": cases[int(0.0*len(cases)):int(0.8*len(cases))],
            "val": cases[int(0.8*len(cases)):int(0.9*len(cases))],
            "test": cases[int(0.9*len(cases)):]}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(fold, f, indent=2)
    return out_path
