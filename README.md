# Brain Tumor Segmentation — U-Net (2D/3D) + MedSAM (LoRA)

**Final-presentation–ready** repo for CSUDH CSC 590/595.
This version removes placeholders and provides a clean, *ready-to-run* pipeline on BraTS/MSD:

- Real **NIfTI** data loader (BraTS/MSD Task01_BrainTumour).
- **MONAI** augmentations + mixed precision.
- **U-Net 2D/3D** baselines with sliding-window inference.
- **Dice/HD95** metrics with spacing-aware computation.
- **TensorBoard** logging, early stopping, best checkpointing.
- **MedSAM LoRA** fine-tuning scaffold (plug in your SAM/MedSAM weights).

> You only need to set your dataset path in the configs (`configs/*.yaml`).

## Quickstart
```bash
# 1) Install
pip install -r requirements.txt

# 2) Convert BraTS/MSD NIfTI -> NPZ cache (fast I/O)
python scripts/convert_brats_to_npz.py \
  --msd_root /path/to/Task01_BrainTumour \
  --out_root ./data/Task01_BrainTumour \
  --folds 5 --fold_id 0

# 3) Train
python -m src.train_unet --config configs/unet2d.yaml
# or 3D
python -m src.train_unet --config configs/unet3d.yaml

# 4) Evaluate + export overlays
python -m src.evaluate --run_dir outputs/unet2d_run
python scripts/make_report_assets.py --run_dir outputs/unet2d_run
```

## Notes
- Predictions and metrics are stored under `outputs/<run_name>/`.
- Use `tensorboard --logdir outputs` to visualize curves.
- For MedSAM: install the SAM/MedSAM package, provide a checkpoint, and use `configs/medsam_lora.yaml` with `src/finetune_medsam.py`.


## Part 3 — Side-by-side comparison
Generate overlays and a CSV table comparing U-Net vs MedSAM on the same slices:

```bash
python scripts/compare_methods.py \
  --unet_run outputs/unet2d_run \
  --sam_run outputs/medsam_lora_run \
  --data_root ./data/Task01_BrainTumour \
  --splits ./splits/split_0.json \
  --mode test \
  --out_dir assets/comparison \
  --num_cases 20
```
