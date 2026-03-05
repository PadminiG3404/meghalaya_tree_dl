"""
stage2_dataset_verify.py
========================
Stage 2 Verification — MeghalayaHDF5Dataset loading and integrity check

Gates verified:
  2A  Dataset instantiation for train / val / test splits
  2B  __len__ returns correct sample counts
  2C  __getitem__ shapes and dtypes are correct for every sample
  2D  No NaN / Inf in hs_patch or lidar_voxel across all samples
  2E  species_label values are in valid range [0, num_species-1]
  2F  Augmentation mode produces identical shapes
  2G  Cache-in-memory mode produces identical results

Usage::
    python scripts/stage2_dataset_verify.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import torch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.hdf5_dataset import MeghalayaHDF5Dataset

PASS_COUNT = 0
FAIL_COUNT = 0
FAIL_MSGS: list[str] = []

EXPECTED_COUNTS = {"train.h5": 150, "val.h5": 50, "test.h5": 50}
NUM_SPECIES = 10

HS_SHAPE    = (34, 32, 32)
LIDAR_SHAPE = (4, 16, 16, 32)


def _ok(msg: str) -> None:
    global PASS_COUNT
    PASS_COUNT += 1
    print(f"  \u2713 {msg}")


def _fail(msg: str) -> None:
    global FAIL_COUNT
    FAIL_COUNT += 1
    FAIL_MSGS.append(msg)
    print(f"  \u2717 FAIL: {msg}")


def _section(title: str) -> None:
    print(f"\n{chr(0x2500)*3} {title} {chr(0x2500)*50}")


# -----------------------------------------------------------------------
# 2A  Instantiation
# -----------------------------------------------------------------------
_section("2A  Dataset instantiation")
datasets: dict[str, MeghalayaHDF5Dataset] = {}

for split in EXPECTED_COUNTS:
    h5_path = ROOT / "data" / "processed" / split
    try:
        ds = MeghalayaHDF5Dataset(h5_path, augment=(split == "train.h5"))
        datasets[split] = ds
        _ok(f"{split}: instantiated  augment={ds.augment}")
    except Exception as exc:
        _fail(f"{split} instantiation failed: {exc}")
        traceback.print_exc()


# -----------------------------------------------------------------------
# 2B  Length check
# -----------------------------------------------------------------------
_section("2B  __len__ correctness")

for split, ds in datasets.items():
    expected = EXPECTED_COUNTS[split]
    actual   = len(ds)
    if actual == expected:
        _ok(f"{split}: len={actual}")
    else:
        _fail(f"{split}: len={actual}, expected {expected}")


# -----------------------------------------------------------------------
# 2C  Per-sample shape / dtype  (iterate all)
# -----------------------------------------------------------------------
_section("2C  Per-sample shapes and dtypes (full iteration)")

EXPECTED_SCHEMA = {
    "hs_patch":      {"shape": HS_SHAPE,    "dtype": torch.float32},
    "lidar_voxel":   {"shape": LIDAR_SHAPE, "dtype": torch.float32},
    "species_label": {"shape": (),          "dtype": torch.int64},
    "height":        {"shape": (),          "dtype": torch.float32},
    "crown_area":    {"shape": (),          "dtype": torch.float32},
    "agb":           {"shape": (),          "dtype": torch.float32},
    "tree_id":       {"shape": (),          "dtype": torch.int64},
    "x":             {"shape": (),          "dtype": torch.float64},
    "y":             {"shape": (),          "dtype": torch.float64},
}

for split, ds in datasets.items():
    shape_errors = 0
    for idx in range(len(ds)):
        sample = ds[idx]
        for key, spec in EXPECTED_SCHEMA.items():
            if key not in sample:
                shape_errors += 1
                continue
            t = sample[key]
            expected_shape = spec["shape"]
            expected_dtype = spec["dtype"]
            if tuple(t.shape) != expected_shape:
                _fail(f"{split}[{idx}] {key}: shape={tuple(t.shape)}, expected={expected_shape}")
                shape_errors += 1
            if t.dtype != expected_dtype:
                _fail(f"{split}[{idx}] {key}: dtype={t.dtype}, expected={expected_dtype}")
                shape_errors += 1
    if shape_errors == 0:
        _ok(f"{split}: all {len(ds)} samples have correct shapes / dtypes")


# -----------------------------------------------------------------------
# 2D  NaN / Inf scan
# -----------------------------------------------------------------------
_section("2D  NaN / Inf scan across all samples")

FLOAT_TENSOR_KEYS = ("hs_patch", "lidar_voxel", "height", "crown_area", "agb")

for split, ds in datasets.items():
    nan_inf_count = 0
    for idx in range(len(ds)):
        sample = ds[idx]
        for key in FLOAT_TENSOR_KEYS:
            if key not in sample:
                continue
            t = sample[key]
            if not torch.isfinite(t).all():
                nan_inf_count += 1
    if nan_inf_count == 0:
        _ok(f"{split}: no NaN/Inf across {len(ds)} samples × {len(FLOAT_TENSOR_KEYS)} float keys")
    else:
        _fail(f"{split}: {nan_inf_count} NaN/Inf value(s) found")


# -----------------------------------------------------------------------
# 2E  Species label range
# -----------------------------------------------------------------------
_section("2E  species_label range")

for split, ds in datasets.items():
    labels = [ds[i]["species_label"].item() for i in range(len(ds))]
    lo, hi = min(labels), max(labels)
    if lo >= 0 and hi < NUM_SPECIES:
        _ok(f"{split}: species_label range=[{lo},{hi}]  (valid [0,{NUM_SPECIES-1}])")
    else:
        _fail(f"{split}: species_label out of range [{lo},{hi}] for num_species={NUM_SPECIES}")


# -----------------------------------------------------------------------
# 2F  Augmentation produces same shapes
# -----------------------------------------------------------------------
_section("2F  Augmentation shape stability")

try:
    ds_aug = MeghalayaHDF5Dataset(ROOT / "data" / "processed" / "train.h5", augment=True)
    shape_errors = 0
    for _ in range(20):  # test 20 random random-augmented samples
        idx = int(np.random.randint(0, len(ds_aug)))
        samp = ds_aug[idx]
        if tuple(samp["hs_patch"].shape) != HS_SHAPE:
            shape_errors += 1
        if tuple(samp["lidar_voxel"].shape) != LIDAR_SHAPE:
            shape_errors += 1
    if shape_errors == 0:
        _ok("Augmented train samples: 20 random samples have correct shapes")
    else:
        _fail(f"Augmented samples: {shape_errors} shape mismatche(s)")
except Exception as exc:
    _fail(f"Augmentation test failed: {exc}")


# -----------------------------------------------------------------------
# 2G  Cache-in-memory mode
# -----------------------------------------------------------------------
_section("2G  cache_in_memory mode")

try:
    ds_cached = MeghalayaHDF5Dataset(
        ROOT / "data" / "processed" / "val.h5",
        augment=False,
        cache_in_memory=True,
    )
    samp_stream = datasets["val.h5"][0]
    samp_cached = ds_cached[0]
    hs_close  = torch.allclose(samp_stream["hs_patch"],  samp_cached["hs_patch"])
    lid_close = torch.allclose(samp_stream["lidar_voxel"], samp_cached["lidar_voxel"])
    if hs_close and lid_close:
        _ok("cache_in_memory: tensors match streaming mode for sample[0]")
    else:
        _fail(f"cache_in_memory mismatch vs streaming  hs={hs_close}  lidar={lid_close}")
except Exception as exc:
    _fail(f"cache_in_memory test failed: {exc}")


# ======================================================================
# Summary
# ======================================================================
print("\n" + "=" * 60)
if FAIL_COUNT == 0:
    print(f"  STAGE 2 PASSED — {PASS_COUNT} check(s) passed, 0 failures.")
    print("""
  Summary:
    MeghalayaHDF5Dataset  : instantiation OK for all splits
    __len__               : 150 / 50 / 50 verified
    Per-sample shapes     : (34,32,32) hs  (4,16,16,32) lidar  scalars OK
    NaN / Inf scan        : clean across ALL samples
    species_label range   : within [0, 9]
    Augmentation          : shape-stable
    cache_in_memory       : matches streaming

  Proceed to Stage 3 (Spatial split).
""")
    sys.exit(0)
else:
    print(f"  STAGE 2 FAILED — {PASS_COUNT} passed, {FAIL_COUNT} failed.")
    for m in FAIL_MSGS:
        print(f"  [FAIL] {m}")
    sys.exit(1)
