# Meghalaya Tree DL

**Deep Learning for Tree Species Identification and Structural Parameter Extraction  
in Meghalaya using UAV Hyperspectral and LiDAR imagery**

PhD-level research production system — PyTorch 2.x multimodal multi-task pipeline.

---

## Project Structure

```
meghalaya_tree_dl/
│
├── configs/
│   ├── __init__.py              # load_config() utility
│   └── config.yaml              # Master YAML — all hyperparameters & paths
│
├── data/
│   ├── hyperspectral/raw/       # Raw HS rasters (.tif / ENVI .img + .hdr)
│   ├── lidar/raw/               # Raw point clouds (.las / .laz)
│   ├── processed/               # HDF5 splits: train.h5 | val.h5 | test.h5
│   └── hdf5_dataset.py          # MeghalayaHDF5Dataset (PyTorch Dataset)
│
├── preprocessing/
│   ├── hyperspectral_preprocess.py   # Band removal, SNV, normalisation, patches
│   ├── lidar_preprocess.py           # Height norm, clip, voxelisation
│   └── co_registration.py            # CRS alignment, common extent, coord export
│
├── models/
│   ├── spectral_spatial_3dcnn.py     # 3D-CNN backbone  (B,34,32,32) → (B,256)
│   ├── transformer_encoder.py        # Transformer CLS encoder  (B,256) → (B,256)
│   ├── lidar_branch.py               # LiDAR 3D-CNN  (B,4,16,16,32) → (B,128)
│   ├── fusion_module.py              # concat_project | cross_attention → (B,256)
│   └── multitask_head.py             # species logits + height + crown + AGB
│
├── training/
│   ├── losses.py          # FocalLoss, HuberLoss, LogMSELoss, UncertaintyMTL
│   ├── spatial_split.py   # block | checkerboard | kmeans_spatial splitter
│   └── trainer.py         # AMP loop, grad clip, cosine LR, early stop, W&B
│
├── evaluation/
│   ├── metrics.py             # Classification + regression metric accumulators
│   └── statistical_tests.py   # McNemar, Wilcoxon, Bootstrap CI
│
├── tests/
│   ├── test_shapes.py         # Shape-contract xfail tests for all model modules
│   └── test_losses.py         # Loss scalar / gradient-flow xfail tests
│
├── checkpoints/               # Saved .pt checkpoints (git-ignored)
├── logs/                      # Training logs (git-ignored)
├── main.py                    # CLI entry point (preprocess|train|evaluate|predict)
├── pyproject.toml             # ruff + mypy + pytest config
├── requirements.txt           # Pinned Python dependencies
└── .gitignore
```

---

## Input Tensor Specifications

| Modality      | Shape                | dtype   | Description                             |
| ------------- | -------------------- | ------- | --------------------------------------- |
| Hyperspectral | `(B, 34, 32, 32)`    | float32 | 34 spectral bands × 32×32 spatial patch |
| LiDAR voxel   | `(B, 4, 16, 16, 32)` | float32 | density, intensity, mean_z, std_z       |

---

## Output Heads

| Head            | Shape    | Loss       |
| --------------- | -------- | ---------- |
| Species logits  | `(B, C)` | Focal Loss |
| Height (m)      | `(B, 1)` | Huber Loss |
| Crown area (m²) | `(B, 1)` | Log-MSE    |
| AGB (Mg/ha)     | `(B, 1)` | Log-MSE    |

Multi-task loss is uncertainty-weighted (Kendall et al., 2018).

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Preprocess raw data
python main.py --config configs/config.yaml --mode preprocess

# Train
python main.py --config configs/config.yaml --mode train

# Evaluate
python main.py --config configs/config.yaml --mode evaluate --ckpt checkpoints/best.pt
```

---

## Configuration

All hyperparameters, paths, and flags are controlled by `configs/config.yaml`.  
**No values are hardcoded** in any source module.

---

## Spatial Splitting

Random pixel-based splitting is **prohibited**.  
Three spatially-independent strategies are supported:

- `block` — rectangular tile assignment
- `checkerboard` — alternating grid pattern
- `kmeans_spatial` — cluster-based (non-rectangular AOI)

---

## References

- Kendall, A., Gal, Y., & Cipolla, R. (2018). Multi-task learning using uncertainty to weigh losses for scene geometry and semantics. _CVPR_.
- Valavi, R. et al. (2019). blockCV: Spatial cross-validation in R. _Methods in Ecology and Evolution_, 10(2).
