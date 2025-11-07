import os, numpy as np, matplotlib.pyplot as plt
def overlay_slice(img, pred, gt, out_path, alpha=0.4):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig = plt.figure(figsize=(10,4))
    ax1 = fig.add_subplot(1,3,1); ax1.imshow(img, cmap='gray'); ax1.set_title('Image'); ax1.axis('off')
    ax2 = fig.add_subplot(1,3,2); ax2.imshow(img, cmap='gray'); ax2.imshow(pred, alpha=alpha); ax2.set_title('Prediction'); ax2.axis('off')
    ax3 = fig.add_subplot(1,3,3); ax3.imshow(img, cmap='gray'); ax3.imshow(gt, alpha=alpha); ax3.set_title('Ground Truth'); ax3.axis('off')
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)
