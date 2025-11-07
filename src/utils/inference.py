import os, numpy as np, torch, torch.nn.functional as F, nibabel as nib

@torch.no_grad()
def sliding_window_inference_3d(model, vol, window_size=(128,128,128), overlap=(32,32,32), device='cuda', num_classes=4):
    C, Z, Y, X = vol.shape
    wz, wy, wx = window_size
    oz, oy, ox = overlap
    logits = torch.zeros((num_classes, Z, Y, X), dtype=torch.float32, device=device)
    counts = torch.zeros((1, Z, Y, X), dtype=torch.float32, device=device)
    for z in range(0, max(1, Z - wz + 1), max(1, wz - oz)):
        for y in range(0, max(1, Y - wy + 1), max(1, wy - oy)):
            for x in range(0, max(1, X - wx + 1), max(1, wx - ox)):
                patch = vol[:, z:z+wz, y:y+wy, x:x+wx]
                out = model(patch.unsqueeze(0).to(device))
                out = F.softmax(out, dim=1)[0]
                logits[:, z:z+wz, y:y+wy, x:x+wx] += out
                counts[:, z:z+wz, y:y+wy, x:x+wx] += 1
    logits = logits / counts.clamp_min(1)
    return torch.argmax(logits, dim=0).cpu().numpy()

def save_nifti(mask: np.ndarray, affine, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.int16), affine), path)
