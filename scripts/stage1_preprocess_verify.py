"""
stage1_preprocess_verify.py
===========================
Stage 1 Verification — Offline Preprocessing Pipeline Check

Gates verified:
  1A  Preprocessing modules import cleanly
  1B  HyperspectralPreprocessor: run_train_scene on synthetic tile
       → patches (N, 34, 32, 32) float32, no NaNs
  1C  voxelize_tree_crown: synthetic LAS points → (4, 16, 16, 32) float32, [0,1]
  1D  HDF5 splits: train/val/test have correct schema and shapes
  1E  No NaNs / Infs in any HDF5 split key

Usage::
    python scripts/stage1_preprocess_verify.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# Make project root importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS_COUNT = 0
FAIL_COUNT = 0
FAIL_MSGS: list[str] = []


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
# 1A  Module imports
# -----------------------------------------------------------------------
_section("1A  Preprocessing module imports")

try:
    from preprocessing.hyperspectral_preprocess import (
        HyperspectralPreprocessor,
        HyperspectralPreprocessConfig,
        voxelize_tree_crown as _dummy,   # not in HS module — test import only
    )
except ImportError:
    pass  # voxelize_tree_crown is in lidar module

try:
    from preprocessing.hyperspectral_preprocess import (
        HyperspectralPreprocessor,
        HyperspectralPreprocessConfig,
    )
    _ok("preprocessing.hyperspectral_preprocess imported")
except Exception as exc:
    _fail(f"hyperspectral_preprocess import failed: {exc}")

try:
    from preprocessing.lidar_preprocess import (
        LiDARPreprocessor,
        LiDARPreprocessConfig,
        voxelize_tree_crown,
    )
    _ok("preprocessing.lidar_preprocess imported")
except Exception as exc:
    _fail(f"lidar_preprocess import failed: {exc}")
    traceback.print_exc()


# -----------------------------------------------------------------------
# 1B  Hyperspectral: run_train_scene on synthetic tile
# -----------------------------------------------------------------------
_section("1B  HyperspectralPreprocessor.run_train_scene")

try:
    from preprocessing.hyperspectral_preprocess import (
        HyperspectralPreprocessor,
        HyperspectralPreprocessConfig,
        OUTPUT_CHANNELS as HS_OUT_CH,
        PATCH_SIZE,
    )

    # Locate first synthetic tile
    hs_raw_dir = ROOT / "data" / "hyperspectral" / "raw"
    hdr_files = sorted(hs_raw_dir.glob("*.hdr"))
    if not hdr_files:
        _fail("No .hdr tiles found in data/hyperspectral/raw — run generate_synthetic_data.py first")
    else:
        hdr_path = hdr_files[0]
        # rasterio reads ENVI via the data file (.raw / .img / .bil), not the header
        data_path = hdr_path.with_suffix(".raw")
        if not data_path.exists():
            # Try .img or .bil
            for ext in (".img", ".bil", ""):
                candidate = hdr_path.with_suffix(ext)
                if candidate.exists() and candidate != hdr_path:
                    data_path = candidate
                    break
        tile_path = data_path  # pass data file to rasterio

        # Build crown centroid pixel coords from tree CSV
        csv_path = ROOT / "data" / "processed" / "tree_coordinates.csv"
        df = pd.read_csv(csv_path)
        # Tile spatial bounds from ENVI header
        def _parse_hdr(p: Path) -> dict:
            d = {}
            for line in p.read_text(encoding="utf-8").splitlines():
                if "=" in line:
                    k, _, v = line.partition("=")
                    d[k.strip()] = v.strip()
            return d
        hdr = _parse_hdr(hdr_path)  # parse the .hdr file
        # map_info: UTM, tie_x, tie_y, pixel_size_x, pixel_size_y ...
        map_info = hdr.get("map info", "")
        mi = [v.strip() for v in map_info.strip("{}").split(",")]
        tie_x = float(mi[3])
        tie_y = float(mi[4])
        pix_x = float(mi[5])
        pix_y = float(mi[6])
        n_cols = int(hdr.get("samples", 256))
        n_rows = int(hdr.get("lines", 256))
        tile_xmin = tie_x
        tile_xmax = tie_x + n_cols * pix_x
        tile_ymin = tie_y - n_rows * pix_y
        tile_ymax = tie_y

        # Filter trees spatially within this tile
        in_tile = df[
            (df.x >= tile_xmin) & (df.x <= tile_xmax) &
            (df.y >= tile_ymin) & (df.y <= tile_ymax)
        ]
        print(f"     Tile: {tile_path.name}  trees in tile: {len(in_tile)}")

        if len(in_tile) == 0:
            # Use up to 10 fake centroids near tile centre for test
            cx = (tile_xmin + tile_xmax) / 2
            cy = (tile_ymin + tile_ymax) / 2
            centroids_xy = np.array([[cx + i*5, cy + i*5] for i in range(10)])
        else:
            centroids_xy = in_tile[["x", "y"]].values[:10]

        # Convert to pixel row-col
        col = np.clip(
            ((centroids_xy[:, 0] - tile_xmin) / pix_x).astype(np.int64),
            PATCH_SIZE // 2, n_cols - PATCH_SIZE // 2 - 1,
        )
        row = np.clip(
            ((tile_ymax - centroids_xy[:, 1]) / pix_y).astype(np.int64),
            PATCH_SIZE // 2, n_rows - PATCH_SIZE // 2 - 1,
        )
        centroids_rc = np.stack([row, col], axis=1)

        cfg_hs = HyperspectralPreprocessConfig(
            normalization_stats_path=str(ROOT / "data" / "processed" / "norm_stats.json"),
        )
        preprocessor = HyperspectralPreprocessor(cfg_hs)
        patches = preprocessor.run_train_scene(
            raster_path        = tile_path,
            crown_centroids_rc = centroids_rc,
        )
        N = patches.shape[0]
        assert patches.shape[1:] == (HS_OUT_CH, PATCH_SIZE, PATCH_SIZE), (
            f"Expected (N,{HS_OUT_CH},{PATCH_SIZE},{PATCH_SIZE}), got {patches.shape}"
        )
        nan_count = int(np.isnan(patches).sum())
        if nan_count:
            _fail(f"HS patches contain {nan_count} NaN(s)")
        else:
            _ok(f"HS patches: {patches.shape}  dtype={patches.dtype}  NaNs=0")

except Exception as exc:
    _fail(f"run_train_scene failed: {exc}")
    traceback.print_exc()


# -----------------------------------------------------------------------
# 1C  LiDAR: voxelize_tree_crown on synthetic points
# -----------------------------------------------------------------------
_section("1C  voxelize_tree_crown (LiDAR voxelisation)")

try:
    rng = np.random.default_rng(42)
    cx, cy = 396000.0, 2622000.0
    N_pts = 500
    pts = np.zeros((N_pts, 5), dtype=np.float64)
    pts[:, 0] = cx + rng.uniform(-3.5, 3.5, N_pts)   # X
    pts[:, 1] = cy + rng.uniform(-3.5, 3.5, N_pts)   # Y
    pts[:, 2] = rng.uniform(0.0, 14.0, N_pts)         # Z_norm
    pts[:, 3] = rng.uniform(0.0, 1.0,  N_pts)         # intensity
    pts[:, 4] = rng.integers(1, 3,     N_pts)         # return_no

    voxel = voxelize_tree_crown(
        points     = pts,
        centroid_xy = (cx, cy),
        voxel_resolution = 0.5,
        grid_h = 16, grid_w = 16, grid_d = 32,
    )
    assert voxel.shape == (4, 16, 16, 32), f"Shape mismatch: {voxel.shape}"
    assert voxel.dtype == np.float32,      f"Dtype mismatch: {voxel.dtype}"
    vmin, vmax = float(voxel.min()), float(voxel.max())
    assert vmin >= 0.0 and vmax <= 1.0001, f"Values out of [0,1]: [{vmin},{vmax}]"
    nan_count = int(np.isnan(voxel).sum())
    if nan_count:
        _fail(f"Voxel grid contains {nan_count} NaN(s)")
    else:
        _ok(f"Voxel grid: {voxel.shape}  dtype={voxel.dtype}  range=[{vmin:.3f},{vmax:.3f}]  NaNs=0")

except Exception as exc:
    _fail(f"voxelize_tree_crown failed: {exc}")
    traceback.print_exc()


# -----------------------------------------------------------------------
# 1D  HDF5 splits: schema and shapes
# -----------------------------------------------------------------------
_section("1D  HDF5 split schema verification")

EXPECTED_KEYS = {
    "hs_patch":      {"ndim": 4, "shape_suffix": (34, 32, 32), "dtype": "float32"},
    "lidar_voxel":   {"ndim": 5, "shape_suffix": (4, 16, 16, 32), "dtype": "float32"},
    "species_label": {"ndim": 1, "dtype": "int64"},
    "height":        {"ndim": 1, "dtype": "float32"},
    "crown_area":    {"ndim": 1, "dtype": "float32"},
    "agb":           {"ndim": 1, "dtype": "float32"},
    "tree_id":       {"ndim": 1, "dtype": "int64"},
    "x":             {"ndim": 1, "dtype": "float64"},
    "y":             {"ndim": 1, "dtype": "float64"},
}

for split_name in ("train.h5", "val.h5", "test.h5"):
    h5_path = ROOT / "data" / "processed" / split_name
    if not h5_path.exists():
        _fail(f"{split_name} not found — run generate_synthetic_data.py first")
        continue
    try:
        with h5py.File(h5_path, "r") as f:
            N = len(f["species_label"])
            shape_ok = True
            for key, spec in EXPECTED_KEYS.items():
                if key not in f:
                    _fail(f"{split_name}/{key} missing")
                    shape_ok = False
                    continue
                arr = f[key]
                # ndim check
                if len(arr.shape) != spec["ndim"]:
                    _fail(f"{split_name}/{key}: ndim={len(arr.shape)}, expected {spec['ndim']}")
                    shape_ok = False
                # shape suffix check
                if "shape_suffix" in spec:
                    if tuple(arr.shape[1:]) != spec["shape_suffix"]:
                        _fail(f"{split_name}/{key}: shape {arr.shape}, expected (...,{spec['shape_suffix']})")
                        shape_ok = False
                # dtype check
                if str(arr.dtype) != spec["dtype"]:
                    _fail(f"{split_name}/{key}: dtype={arr.dtype}, expected {spec['dtype']}")
                    shape_ok = False
            if shape_ok:
                _ok(f"{split_name}: N={N}  all keys/shapes/dtypes valid")
    except Exception as exc:
        _fail(f"{split_name} read error: {exc}")


# -----------------------------------------------------------------------
# 1E  No NaNs / Infs in HDF5 tensors
# -----------------------------------------------------------------------
_section("1E  NaN / Inf scan in HDF5 splits")

FLOAT_KEYS = ("hs_patch", "lidar_voxel", "height", "crown_area", "agb")

for split_name in ("train.h5", "val.h5", "test.h5"):
    h5_path = ROOT / "data" / "processed" / split_name
    if not h5_path.exists():
        continue
    try:
        with h5py.File(h5_path, "r") as f:
            any_problem = False
            for key in FLOAT_KEYS:
                if key not in f:
                    continue
                arr = f[key][:]
                n_nan = int(np.isnan(arr).sum())
                n_inf = int(np.isinf(arr).sum())
                if n_nan or n_inf:
                    _fail(f"{split_name}/{key}: NaN={n_nan}  Inf={n_inf}")
                    any_problem = True
            if not any_problem:
                _ok(f"{split_name}: all float keys finite")
    except Exception as exc:
        _fail(f"{split_name} scan error: {exc}")


# ======================================================================
# Summary
# ======================================================================
print("\n" + "=" * 60)
if FAIL_COUNT == 0:
    print(f"  STAGE 1 PASSED — {PASS_COUNT} check(s) passed, 0 failures.")
    print("""
  Summary:
    HS preprocessing  : run_train_scene OK
    LiDAR voxelisation: voxelize_tree_crown OK
    HDF5 splits       : train / val / test schema valid
    Numerical health  : no NaN / Inf in any split

  Proceed to Stage 2 (HDF5 Dataset loading).
""")
    sys.exit(0)
else:
    print(f"  STAGE 1 FAILED — {PASS_COUNT} passed, {FAIL_COUNT} failed.")
    for m in FAIL_MSGS:
        print(f"  [FAIL] {m}")
    sys.exit(1)
