"""
Smoke test for hdf5_dataset.py and lidar_branch.py stubs.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

# ------------------------------------------------------------------ #
# 1.  MeghalayaHDF5Dataset                                           #
# ------------------------------------------------------------------ #
from data.hdf5_dataset import MeghalayaHDF5Dataset

ds = MeghalayaHDF5Dataset("data/processed/train.h5", augment=True)
print(f"[Dataset] len={len(ds)}")
samp = ds[0]
for k, v in samp.items():
    shape = tuple(v.shape) if v.ndim > 0 else v.item()
    print(f"  {k:20s}: shape={shape}  dtype={v.dtype}")

assert samp["hs_patch"].shape    == (34, 32, 32),    "hs_patch shape wrong"
assert samp["lidar_voxel"].shape == (4, 16, 16, 32), "lidar_voxel shape wrong"
assert samp["species_label"].ndim == 0,              "species_label not scalar"
print("[Dataset] PASSED\n")

# ------------------------------------------------------------------ #
# 2.  LiDAREncoder                                                    #
# ------------------------------------------------------------------ #
from models.lidar_branch import LiDAREncoder, LiDAREncoderConfig

cfg = LiDAREncoderConfig()
enc = LiDAREncoder(cfg)
n_params = sum(p.numel() for p in enc.parameters() if p.requires_grad)
print(f"[LiDAREncoder] trainable params: {n_params:,}")

x = torch.randn(8, 4, 16, 16, 32)
out = enc(x)
print(f"[LiDAREncoder] output shape: {tuple(out.shape)}  (expected (8, 128))")
assert out.shape == (8, 128), f"Shape mismatch: {out.shape}"
print("[LiDAREncoder] PASSED\n")

print("=" * 50)
print("ALL STUB SMOKE TESTS PASSED")
