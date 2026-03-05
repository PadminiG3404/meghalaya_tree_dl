"""
generate_synthetic_data.py
==========================
Generates realistic synthetic raw input data for full end-to-end
pipeline validation (Stage 0 → Stage 10).

Output structure
----------------
data/hyperspectral/raw/
    tile_001.hdr  + tile_001.raw   (ENVI binary, 50 bands, 256×256 pixels)
    tile_002.hdr  + tile_002.raw
    tile_003.hdr  + tile_003.raw

data/lidar/raw/
    flightline_001.las             (LAS 1.2, ~15 000 ground/veg points)
    flightline_002.las

data/processed/
    tree_coordinates.csv           (200 trees, UTM 45N, 10 species)

Design decisions
----------------
- UTM Zone 45N (EPSG:32645) — Meghalaya bounding box
  Easting  : 395 000 – 410 000 m
  Northing : 2 620 000 – 2 630 000 m
- Spectral range: 400–2500 nm, 50 bands → subset to 34 by preprocessing
- Tree heights: log-normal 5–40 m (tropical forest)
- Species 0–9 with realistic imbalance (Pinus, Quercus, Shorea, etc.)
- Spatial clustering: trees in 10 clumps to make spatial split meaningful
- All values reproducible under seed=42
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------
ROOT   = Path(__file__).resolve().parents[1]
HS_DIR = ROOT / "data" / "hyperspectral" / "raw"
LAS_DIR= ROOT / "data" / "lidar" / "raw"
PROC   = ROOT / "data" / "processed"

for d in (HS_DIR, LAS_DIR, PROC):
    d.mkdir(parents=True, exist_ok=True)

RNG    = np.random.default_rng(42)

# UTM 45N bounding box (Meghalaya approximate)
ORIGIN_E = 395_000.0   # easting  (m)
ORIGIN_N = 2_620_000.0 # northing (m)
AREA_M   = 5_000.0     # 5 km × 5 km study area

# -----------------------------------------------------------------------
# Species table  (10 classes)
# -----------------------------------------------------------------------
SPECIES = {
    0: ("Pinus kesiya",          0.20),
    1: ("Quercus serrata",       0.15),
    2: ("Shorea robusta",        0.12),
    3: ("Schima wallichii",      0.11),
    4: ("Alnus nepalensis",      0.10),
    5: ("Castanopsis tribuloides", 0.09),
    6: ("Magnolia griffithii",   0.08),
    7: ("Rhododendron arboreum", 0.07),
    8: ("Terminalia myriocarpa", 0.05),
    9: ("Betula alnoides",       0.03),
}
SP_PROBS = np.array([v[1] for v in SPECIES.values()])
SP_PROBS /= SP_PROBS.sum()

N_TREES  = 250   # labelled trees
N_BANDS  = 50    # raw spectral bands (preprocessing will select 34)
TILE_PIX = 256   # tile size in pixels
PIX_M    = 1.0   # 1 m / pixel GSD


# ═══════════════════════════════════════════════════════════════════════
# 1.  FIELD CSV
# ═══════════════════════════════════════════════════════════════════════

def generate_field_csv() -> Path:
    """Generate tree_coordinates.csv with realistic clustering."""
    print("  [CSV] Generating field samples …")

    # 10 spatial clusters (mimics forest clump structure)
    n_clusters   = 10
    cluster_ctrs = np.column_stack([
        ORIGIN_E + RNG.uniform(500, AREA_M - 500, n_clusters),
        ORIGIN_N + RNG.uniform(500, AREA_M - 500, n_clusters),
    ])

    rows = []
    for tree_id in range(N_TREES):
        clust = RNG.integers(0, n_clusters)
        cx, cy = cluster_ctrs[clust]
        x = cx + RNG.normal(0, 150)   # ~150 m spread per cluster
        y = cy + RNG.normal(0, 150)
        # Clip to study area
        x = float(np.clip(x, ORIGIN_E + 100, ORIGIN_E + AREA_M - 100))
        y = float(np.clip(y, ORIGIN_N + 100, ORIGIN_N + AREA_M - 100))

        species = int(RNG.choice(10, p=SP_PROBS))

        # Biophysical parameters — log-normal distributions
        height     = float(np.clip(RNG.lognormal(2.8, 0.4), 4.0, 45.0))
        crown_area = float(np.clip(RNG.lognormal(2.5, 0.5), 4.0, 80.0))
        agb        = float(np.clip(
            0.25 * height ** 2.1 * crown_area ** 0.3 * RNG.lognormal(0, 0.15),
            1.0, 500.0,
        ))

        rows.append({
            "tree_id":      tree_id,
            "x":            round(x, 3),
            "y":            round(y, 3),
            "species_label": species,
            "height":       round(height, 2),
            "crown_area":   round(crown_area, 2),
            "agb":          round(agb, 2),
        })

    df   = pd.DataFrame(rows)
    path = PROC / "tree_coordinates.csv"
    df.to_csv(path, index=False)

    print(f"  [CSV] ✓  {len(df)} trees  |  {df.species_label.nunique()} species")
    print(f"       Easting  : {df.x.min():.0f} – {df.x.max():.0f} m")
    print(f"       Northing : {df.y.min():.0f} – {df.y.max():.0f} m")
    print(f"       Height   : {df.height.min():.1f} – {df.height.max():.1f} m")
    return path


# ═══════════════════════════════════════════════════════════════════════
# 2.  ENVI HYPERSPECTRAL TILES
# ═══════════════════════════════════════════════════════════════════════

# Tile grid: 3 tiles covering different sub-areas
TILE_DEFS = [
    ("tile_001", ORIGIN_E,          ORIGIN_N + 2_000),
    ("tile_002", ORIGIN_E + 1_800,  ORIGIN_N + 2_000),
    ("tile_003", ORIGIN_E,          ORIGIN_N),
]

def _envi_header(
    name: str, lines: int, samples: int, bands: int,
    ul_e: float, ul_n: float, pixel_m: float,
) -> str:
    """Return an ENVI .hdr string."""
    wl = ",\n ".join(
        f"{400 + i * (2100 / (bands - 1)):.2f}" for i in range(bands)
    )
    return (
        f"ENVI\n"
        f"description = {{ Synthetic UAV hyperspectral - Meghalaya validation }}\n"
        f"samples = {samples}\n"
        f"lines   = {lines}\n"
        f"bands   = {bands}\n"
        f"header offset = 0\n"
        f"file type = ENVI Standard\n"
        f"data type = 4\n"          # float32
        f"interleave = bil\n"
        f"byte order = 0\n"
        f"map info = {{UTM, 1, 1, {ul_e:.3f}, {ul_n:.3f}, "
        f"{pixel_m:.4f}, {pixel_m:.4f}, 45, North, WGS-84}}\n"
        f"coordinate system string = {{PROJCS[WGS_1984_UTM_Zone_45N]}}\n"
        f"wavelength units = Nanometers\n"
        f"wavelength = {{\n {wl}\n}}\n"
    )


def _simulate_reflectance_cube(lines: int, samples: int, bands: int) -> np.ndarray:
    """Generate a spectrally structured float32 hyperspectral cube (BIL)."""
    # Shape: (lines, bands, samples) — BIL interleave
    # Base vegetation reflectance shape across wavelengths
    wl       = np.linspace(400, 2500, bands)
    veg_spec = (
        0.03 + 0.02 * np.exp(-((wl - 550) / 50) ** 2)        # green peak
        + 0.35 * (wl > 700).astype(float) * (wl < 1300).astype(float)  # NIR plateau
        + 0.20 * (wl > 1600).astype(float) * (wl < 1800).astype(float) # SWIR-1
        + 0.15 * (wl > 2000).astype(float)                    # SWIR-2
    ).astype(np.float32)

    # Spatial variation: random smooth surface
    spatial_var = RNG.standard_normal((lines, samples)).astype(np.float32) * 0.02

    # BIL cube: (lines, bands, samples)
    cube = np.zeros((lines, bands, samples), dtype=np.float32)
    for b in range(bands):
        cube[:, b, :] = veg_spec[b] + spatial_var + \
                        (RNG.standard_normal((lines, samples)) * 0.005).astype(np.float32)

    cube = np.clip(cube, 0.0, 1.0)
    return cube


def generate_hyperspectral_tiles() -> list[Path]:
    """Write 3 ENVI hyperspectral tiles to data/hyperspectral/raw/."""
    print(f"  [HS]  Generating {len(TILE_DEFS)} hyperspectral tiles …")
    paths = []
    for name, ul_e, ul_n in TILE_DEFS:
        raw_path = HS_DIR / f"{name}.raw"
        hdr_path = HS_DIR / f"{name}.hdr"

        cube = _simulate_reflectance_cube(TILE_PIX, TILE_PIX, N_BANDS)
        cube.tofile(raw_path)   # raw float32 binary

        hdr_path.write_text(
            _envi_header(name, TILE_PIX, TILE_PIX, N_BANDS, ul_e, ul_n, PIX_M),
            encoding="utf-8",
        )
        size_mb = raw_path.stat().st_size / 1e6
        print(f"       {name}: {TILE_PIX}×{TILE_PIX}×{N_BANDS} bands  "
              f"({size_mb:.1f} MB)")
        paths.append(raw_path)

    print(f"  [HS]  ✓  {len(paths)} tiles written.")
    return paths


# ═══════════════════════════════════════════════════════════════════════
# 3.  LAS POINT CLOUDS
# ═══════════════════════════════════════════════════════════════════════

def generate_las_files() -> list[Path]:
    """Write 2 synthetic LAS 1.2 point cloud files using laspy."""
    try:
        import laspy  # type: ignore[import]
    except ImportError:
        print("  [LAS] ⚠  laspy not installed — skipping LAS generation.")
        print("            Install with: pip install laspy[lazrs]")
        return []

    print("  [LAS] Generating 2 LAS flightlines …")

    las_defs = [
        ("flightline_001", ORIGIN_E,          ORIGIN_N,          15_000),
        ("flightline_002", ORIGIN_E + 1_800,  ORIGIN_N + 1_800,  12_000),
    ]
    paths = []

    for name, origin_e, origin_n, n_pts in las_defs:
        path = LAS_DIR / f"{name}.las"

        # ------ Generate point coordinates --------------------------------
        x  = origin_e + RNG.uniform(0, 2000, n_pts)
        y  = origin_n + RNG.uniform(0, 2000, n_pts)

        # Ground and canopy layers
        is_canopy = RNG.random(n_pts) < 0.70
        z_ground   = 1800.0 + RNG.standard_normal(n_pts) * 2.0  # ~1800 m ASL (Meghalaya)
        z_canopy   = RNG.lognormal(2.8, 0.4, n_pts)              # canopy height above ground
        z = np.where(is_canopy, z_ground + z_canopy, z_ground).astype(np.float64)

        intensity         = RNG.integers(0, 65535, n_pts, dtype=np.uint16)
        return_number     = RNG.integers(1, 4, n_pts, dtype=np.uint8)
        number_of_returns = np.maximum(return_number,
                            RNG.integers(1, 4, n_pts, dtype=np.uint8)).astype(np.uint8)
        # Classification: 2=ground, 5=high veg, 3/4=low/med veg
        classification    = np.where(
            is_canopy,
            RNG.choice([3, 4, 5], n_pts, p=[0.2, 0.3, 0.5]),
            2,
        ).astype(np.uint8)

        # ------ Write LAS 1.2 header-only file (binary, no laspy writer) --
        # Use laspy writer API
        header = laspy.LasHeader(point_format=1, version="1.2")
        header.offsets  = np.array([x.min(), y.min(), z.min()])
        header.scales   = np.array([0.001, 0.001, 0.001])

        las = laspy.LasData(header=header)
        las.x = x
        las.y = y
        las.z = z
        las.intensity          = intensity
        las.return_number      = return_number
        las.number_of_returns  = number_of_returns
        las.classification     = classification

        las.write(str(path))
        size_mb = path.stat().st_size / 1e6
        print(f"       {name}: {n_pts:,} points  ({size_mb:.1f} MB)")
        paths.append(path)

    print(f"  [LAS] ✓  {len(paths)} files written.")
    return paths


# ═══════════════════════════════════════════════════════════════════════
# 4.  PREPROCESSED HDF5 (bypass preprocessing for stages 2–10)
# ═══════════════════════════════════════════════════════════════════════

def generate_hdf5_splits(
    field_csv_path: Path,
    n_trees: int = N_TREES,
) -> dict[str, Path]:
    """
    Write train.h5 / val.h5 / test.h5 directly (preprocessed format).

    This lets Stages 2-10 proceed without running the full preprocessing
    pipeline, which requires PDAL, spectral, etc.

    HDF5 schema per file
    --------------------
    /hs_patch        (N, 34, 32, 32)  float32
    /lidar_voxel     (N,  4, 16, 16, 32)  float32
    /species_label   (N,)              int64
    /height          (N,)              float32
    /crown_area      (N,)              float32
    /agb             (N,)              float32
    /tree_id         (N,)              int64
    /x               (N,)              float64
    /y               (N,)              float64
    """
    import h5py

    print("  [H5]  Generating pre-processed HDF5 splits …")

    df = pd.read_csv(field_csv_path)

    # Spatial split: simple 60 / 20 / 20 by sorted x-coordinate blocks
    df_sorted = df.sort_values("x").reset_index(drop=True)
    n = len(df_sorted)
    n_train = int(0.60 * n)
    n_val   = int(0.20 * n)
    splits = {
        "train": df_sorted.iloc[:n_train].copy(),
        "val":   df_sorted.iloc[n_train:n_train + n_val].copy(),
        "test":  df_sorted.iloc[n_train + n_val:].copy(),
    }

    output_paths: dict[str, Path] = {}
    for split_name, sdf in splits.items():
        path = PROC / f"{split_name}.h5"
        ns   = len(sdf)

        # Realistic hyperspectral patches (z-score normalised)
        hs  = RNG.standard_normal((ns, 34, 32, 32)).astype(np.float32)

        # Lidar voxels: binary occupancy + density + intensity + return_ratio
        occ   = (RNG.random((ns, 16, 16, 32)) < 0.4).astype(np.float32)
        dens  = RNG.exponential(0.5, (ns, 16, 16, 32)).astype(np.float32) * occ
        inten = RNG.uniform(0, 1, (ns, 16, 16, 32)).astype(np.float32) * occ
        retr  = RNG.uniform(0, 1, (ns, 16, 16, 32)).astype(np.float32) * occ
        lidar = np.stack([occ, dens, inten, retr], axis=1)  # (N, 4, 16, 16, 32)

        with h5py.File(path, "w") as hf:
            hf.create_dataset("hs_patch",      data=hs,                   compression="gzip")
            hf.create_dataset("lidar_voxel",   data=lidar,                compression="gzip")
            hf.create_dataset("species_label", data=sdf.species_label.values.astype(np.int64))
            hf.create_dataset("height",        data=sdf.height.values.astype(np.float32))
            hf.create_dataset("crown_area",    data=sdf.crown_area.values.astype(np.float32))
            hf.create_dataset("agb",           data=sdf.agb.values.astype(np.float32))
            hf.create_dataset("tree_id",       data=sdf.tree_id.values.astype(np.int64))
            hf.create_dataset("x",             data=sdf.x.values.astype(np.float64))
            hf.create_dataset("y",             data=sdf.y.values.astype(np.float64))

        size_mb = path.stat().st_size / 1e6
        print(f"       {split_name}.h5 : {ns} trees  ({size_mb:.2f} MB)")
        output_paths[split_name] = path

    print(f"  [H5]  ✓  3 HDF5 splits written to {PROC}")
    return output_paths


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 60)
    print("  SYNTHETIC DATA GENERATOR — Meghalaya Tree DL Pipeline")
    print("=" * 60)

    csv_path = generate_field_csv()
    generate_hyperspectral_tiles()
    generate_las_files()
    generate_hdf5_splits(csv_path)

    print()
    print("=" * 60)
    print("  Generation complete. Data layout:")
    print(f"    {HS_DIR.relative_to(ROOT)} : {len(list(HS_DIR.glob('*.raw')))} tile(s)")
    print(f"    {LAS_DIR.relative_to(ROOT)} : {len(list(LAS_DIR.glob('*.las')))} file(s)")
    print(f"    {PROC.relative_to(ROOT)} : {', '.join(p.name for p in PROC.glob('*.h5'))}")
    print(f"    {(PROC / 'tree_coordinates.csv').relative_to(ROOT)} : field samples")
    print("=" * 60)
    print()
    print("  Proceed to Stage 0 verification:")
    print("    python scripts/stage0_verify.py")


if __name__ == "__main__":
    main()
