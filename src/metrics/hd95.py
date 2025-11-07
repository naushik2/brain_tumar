import numpy as np
from scipy.ndimage import distance_transform_edt

def surface_distances(mask1: np.ndarray, mask2: np.ndarray, spacing: tuple) -> np.ndarray:
    # Compute distances from surface of mask1 to mask2
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    if not mask1.any() and not mask2.any():
        return np.array([0.0], dtype=np.float32)
    if not mask1.any() or not mask2.any():
        # one empty, distance undefined; return large value
        return np.array([np.inf], dtype=np.float32)

    # Surfaces
    from scipy.ndimage import binary_erosion
    s1 = mask1 ^ binary_erosion(mask1)
    s2 = mask2 ^ binary_erosion(mask2)

    dt = distance_transform_edt(~s2, sampling=spacing)
    d12 = dt[s1]

    dt2 = distance_transform_edt(~s1, sampling=spacing)
    d21 = dt2[s2]

    return np.concatenate([d12, d21], axis=0)

def hd95(mask1: np.ndarray, mask2: np.ndarray, spacing=(1.0,1.0,1.0)) -> float:
    d = surface_distances(mask1, mask2, spacing)
    if np.isinf(d).all():
        return float(np.inf)
    return float(np.percentile(d, 95))
