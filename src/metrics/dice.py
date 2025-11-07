import numpy as np

def dice_score(pred: np.ndarray, target: np.ndarray, epsilon: float = 1e-6) -> float:
    # pred/target are binary masks of same shape
    inter = (pred & target).sum()
    union = pred.sum() + target.sum()
    return (2.0 * inter + epsilon) / (union + epsilon)

def dice_per_class(pred_labels: np.ndarray, true_labels: np.ndarray, classes: list) -> dict:
    out = {}
    for c in classes:
        p = (pred_labels == c)
        t = (true_labels == c)
        out[int(c)] = dice_score(p, t)
    return out

def dice_macro(d: dict) -> float:
    if not d:
        return 0.0
    return float(np.mean([v for k, v in d.items() if k != 0]))  # exclude background
