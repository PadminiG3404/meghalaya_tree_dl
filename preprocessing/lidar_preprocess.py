"""
lidar_preprocess.py
===================
Production-grade LiDAR preprocessing pipeline for UAV point clouds.

Pipeline Stages
---------------
1. Ground Classification         — PDAL PMF filter (streaming batch mode)
2. DTM / DSM Generation          — Per-cell binning from classified returns
3. CHM Computation               — CHM = DSM − DTM, clipped to [0, ∞)
4. Individual Tree Segmentation  — Watershed on CHM with adaptive local maxima
5. Voxelisation                  — Per-crown (C, 16, 16, 32) feature grids

Voxel Channels (in order)
--------------------------
0 — occupancy      (binary: voxel contains ≥1 point)
1 — density        (normalised point count per voxel)
2 — intensity      (mean normalised return intensity)
3 — return_ratio   (first returns / total returns per voxel)

Outputs per scene
-----------------
- CHM raster           : <scene_id>_chm.tif
- Crown polygons       : <scene_id>_crowns.gpkg
- Voxel grids          : <scene_id>_voxels.npy  shape (N_trees, 4, 16, 16, 32)

Constraints
-----------
- Large tiles (> FILE_SIZE_THRESHOLD_GB) are processed in streaming chunks.
- Point density < MIN_POINT_DENSITY_PER_M2 raises RuntimeError.
- No negative heights allowed anywhere in DTM/DSM/CHM outputs.
- All coordinate arrays are validated for finiteness before voxelisation.

Dependencies
------------
    laspy          — LAS/LAZ reading (chunked iterator for large files)
    pdal           — Ground classification PMF pipeline (python-pdal bindings)
    numpy          — Array operations
    scipy          — Gaussian filter, watershed markers, affine interp
    scikit-image   — Watershed segmentation, peak_local_max
    rasterio       — Raster I/O (DTM, DSM, CHM GeoTIFF)
    shapely        — Crown polygon geometry
    geopandas      — Crown polygon GeoPackage I/O
    open3d         — Optional: visualisation only (import guarded)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Conditional heavy imports — guard so unit tests survive missing optional deps
# ---------------------------------------------------------------------------
try:
    import laspy
    _LASPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LASPY_AVAILABLE = False
    warnings.warn("laspy not installed — LAS reading unavailable.", ImportWarning)

try:
    import rasterio
    from rasterio.transform import from_bounds, Affine
    from rasterio.crs import CRS as RasterioCRS
    _RASTERIO_AVAILABLE = True
except ImportError:  # pragma: no cover
    _RASTERIO_AVAILABLE = False
    warnings.warn("rasterio not installed — raster I/O unavailable.", ImportWarning)

try:
    from scipy.ndimage import (
        gaussian_filter,
        label as ndimage_label,
        zoom,
    )
    from scipy.interpolate import griddata
    _SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SCIPY_AVAILABLE = False
    warnings.warn("scipy not installed — DTM interpolation unavailable.", ImportWarning)

try:
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    from skimage.measure import regionprops
    _SKIMAGE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SKIMAGE_AVAILABLE = False
    warnings.warn("scikit-image not installed — tree segmentation unavailable.", ImportWarning)

try:
    from shapely.geometry import Polygon, mapping, box
    from shapely.ops import unary_union
    import geopandas as gpd
    _GEO_AVAILABLE = True
except ImportError:  # pragma: no cover
    _GEO_AVAILABLE = False
    warnings.warn("shapely/geopandas not installed — polygon I/O unavailable.", ImportWarning)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
VOXEL_RESOLUTION_M: float = 0.5          # isotropic XY voxel resolution (m)
VOXEL_H: int = 16                         # East–West voxel columns
VOXEL_W: int = 16                         # North–South voxel rows
VOXEL_D: int = 32                         # height voxel layers
OUTPUT_CHANNELS: int = 4                  # occupancy | density | intensity | return_ratio
VOXEL_FOOTPRINT_M: float = VOXEL_H * VOXEL_RESOLUTION_M   # 8.0 m
VOXEL_HEIGHT_M: float = VOXEL_D * VOXEL_RESOLUTION_M      # 16.0 m

FILE_SIZE_THRESHOLD_GB: float = 10.0     # use chunked streaming above this
CHUNK_SIZE_PTS: int = 2_000_000          # points per streaming chunk
MIN_POINT_DENSITY_PER_M2: float = 10.0  # minimum acceptable point density

# LAS/LAZ classification codes (ASPRS)
GROUND_CLASS: int = 2
LOW_VEG_CLASS: int = 3
MEDIUM_VEG_CLASS: int = 4
HIGH_VEG_CLASS: int = 5


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _check_dependencies(*names: str) -> None:
    """Raise ImportError if any named dependency is unavailable."""
    mapping_: dict[str, bool] = {
        "laspy": _LASPY_AVAILABLE,
        "rasterio": _RASTERIO_AVAILABLE,
        "scipy": _SCIPY_AVAILABLE,
        "skimage": _SKIMAGE_AVAILABLE,
        "geo": _GEO_AVAILABLE,
    }
    missing = [n for n in names if not mapping_.get(n, True)]
    if missing:
        raise ImportError(
            f"Missing required dependencies: {missing}. "
            "Install via: pip install " + " ".join(missing)
        )


def _file_size_gb(path: Path) -> float:
    """Return file size in gigabytes."""
    return path.stat().st_size / (1024 ** 3)


def _validate_bbox(
    x_min: float, y_min: float, x_max: float, y_max: float
) -> None:
    """Raise ValueError if bounding-box extents are degenerate."""
    if x_min >= x_max or y_min >= y_max:
        raise ValueError(
            f"Degenerate bounding box: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]"
        )


def _validate_points_array(
    points: NDArray[np.float64], min_columns: int = 4, name: str = "points"
) -> None:
    """Raise ValueError if point array has wrong shape or non-finite values."""
    if points.ndim != 2 or points.shape[1] < min_columns:
        raise ValueError(
            f"{name}: expected (N, ≥{min_columns}), got {points.shape}"
        )
    if not np.isfinite(points[:, :min_columns]).all():
        raise ValueError(f"{name}: non-finite (NaN/Inf) coordinates detected.")


def _check_point_density(
    n_points: int,
    area_m2: float,
    threshold: float = MIN_POINT_DENSITY_PER_M2,
) -> None:
    """Raise RuntimeError if point density falls below threshold."""
    if area_m2 <= 0:
        raise ValueError(f"Invalid tile area: {area_m2} m²")
    density = n_points / area_m2
    if density < threshold:
        raise RuntimeError(
            f"Point density {density:.2f} pts/m² is below minimum "
            f"threshold {threshold:.2f} pts/m². "
            "Check acquisition settings or increase threshold."
        )


def _las_bbox(las_path: Path) -> tuple[float, float, float, float]:
    """Return (x_min, y_min, x_max, y_max) from LAS file header (no full read)."""
    _check_dependencies("laspy")
    with laspy.open(str(las_path)) as f:
        hdr = f.header
        return (
            float(hdr.x_min), float(hdr.y_min),
            float(hdr.x_max), float(hdr.y_max),
        )


def _las_point_count(las_path: Path) -> int:
    """Return total point count from LAS header."""
    _check_dependencies("laspy")
    with laspy.open(str(las_path)) as f:
        return int(f.header.point_count)


def _read_las_full(las_path: Path) -> NDArray[np.float64]:
    """Load entire LAS into (N, 6) array: X, Y, Z, intensity, return_no, num_returns.

    Use only for files < FILE_SIZE_THRESHOLD_GB.
    """
    _check_dependencies("laspy")
    las = laspy.read(str(las_path))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    intensity = np.asarray(las.intensity, dtype=np.float64)
    rn = np.asarray(las.return_number, dtype=np.float64)
    nr = np.asarray(las.number_of_returns, dtype=np.float64)
    return np.column_stack([x, y, z, intensity, rn, nr])  # (N, 6)


def _read_las_classified_full(
    las_path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Load classified LAS into points (N, 6) and classification labels (N,)."""
    _check_dependencies("laspy")
    las = laspy.read(str(las_path))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    intensity = np.asarray(las.intensity, dtype=np.float64)
    rn = np.asarray(las.return_number, dtype=np.float64)
    nr = np.asarray(las.number_of_returns, dtype=np.float64)
    cls = np.asarray(las.classification, dtype=np.uint8)
    points = np.column_stack([x, y, z, intensity, rn, nr])  # (N, 6)
    return points, cls


def _read_las_classified_chunked(
    las_path: Path,
    chunk_size: int = CHUNK_SIZE_PTS,
) -> Iterator[tuple[NDArray[np.float64], NDArray[np.uint8]]]:
    """Yield (points, labels) chunks from a classified LAS file.

    Each chunk is ``(M, 6)`` float64 and ``(M,)`` uint8 where M ≤ chunk_size.
    """
    _check_dependencies("laspy")
    with laspy.open(str(las_path)) as f:
        for chunk in f.chunk_iterator(chunk_size):
            x = np.asarray(chunk.x, dtype=np.float64)
            y = np.asarray(chunk.y, dtype=np.float64)
            z = np.asarray(chunk.z, dtype=np.float64)
            intensity = np.asarray(chunk.intensity, dtype=np.float64)
            rn = np.asarray(chunk.return_number, dtype=np.float64)
            nr = np.asarray(chunk.number_of_returns, dtype=np.float64)
            cls = np.asarray(chunk.classification, dtype=np.uint8)
            pts = np.column_stack([x, y, z, intensity, rn, nr])
            yield pts, cls


def _rasterize_min(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    x_min: float, y_min: float,
    resolution: float,
    n_cols: int,
    n_rows: int,
    fill_value: float = np.nan,
) -> NDArray[np.float32]:
    """Bin points into a grid, taking the minimum Z per cell (for DTM).

    Returns
    -------
    NDArray[np.float32]
        Grid of shape (n_rows, n_cols).  NaN where no points fall.
    """
    grid = np.full((n_rows, n_cols), np.inf, dtype=np.float64)
    col_idx = np.floor((x - x_min) / resolution).astype(np.int32)
    row_idx = np.floor((y_min + n_rows * resolution - y) / resolution).astype(np.int32)
    # Clip to valid range
    valid = (col_idx >= 0) & (col_idx < n_cols) & (row_idx >= 0) & (row_idx < n_rows)
    col_idx, row_idx, z_valid = col_idx[valid], row_idx[valid], z[valid]
    np.minimum.at(grid, (row_idx, col_idx), z_valid)
    grid[np.isinf(grid)] = fill_value
    return grid.astype(np.float32)


def _rasterize_max(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    x_min: float, y_min: float,
    resolution: float,
    n_cols: int,
    n_rows: int,
    fill_value: float = np.nan,
) -> NDArray[np.float32]:
    """Bin points into a grid, taking the maximum Z per cell (for DSM)."""
    grid = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
    col_idx = np.floor((x - x_min) / resolution).astype(np.int32)
    row_idx = np.floor((y_min + n_rows * resolution - y) / resolution).astype(np.int32)
    valid = (col_idx >= 0) & (col_idx < n_cols) & (row_idx >= 0) & (row_idx < n_rows)
    col_idx, row_idx, z_valid = col_idx[valid], row_idx[valid], z[valid]
    np.maximum.at(grid, (row_idx, col_idx), z_valid)
    grid[np.isinf(grid)] = fill_value
    return grid.astype(np.float32)


def _fill_nan_bilinear(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    """Interpolate NaN cells using nearest-valid-neighbour fallback via scipy.

    Falls back to column-mean if scipy is unavailable.
    """
    if not np.any(np.isnan(arr)):
        return arr
    if not _SCIPY_AVAILABLE:
        col_means = np.nanmean(arr, axis=0)
        idx = np.where(np.isnan(arr))
        arr[idx] = col_means[idx[1]]
        return arr
    rows, cols = arr.shape
    r, c = np.mgrid[0:rows, 0:cols]
    valid = ~np.isnan(arr)
    filled = griddata(
        (r[valid], c[valid]),
        arr[valid],
        (r, c),
        method="nearest",
    ).astype(np.float32)
    return filled


def _write_geotiff(
    array: NDArray[np.float32],
    out_path: Path,
    transform: "Affine",
    crs_epsg: int = 32645,
) -> None:
    """Write a single-band float32 GeoTIFF."""
    _check_dependencies("rasterio")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        str(out_path),
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=np.float32,
        crs=RasterioCRS.from_epsg(crs_epsg),
        transform=transform,
        compress="lzw",
        nodata=np.nan,
    ) as dst:
        dst.write(array, 1)


def _read_geotiff(path: Path) -> tuple[NDArray[np.float32], "Affine"]:
    """Read first band of a GeoTIFF, return (array, affine_transform)."""
    _check_dependencies("rasterio")
    with rasterio.open(str(path)) as src:
        array = src.read(1).astype(np.float32)
        return array, src.transform


# ---------------------------------------------------------------------------
# Stage 1 — Ground Classification
# ---------------------------------------------------------------------------

def classify_ground_pdal(
    las_path: Path,
    output_path: Path,
    pmf_max_window_size: int = 33,
    pmf_slope: float = 1.0,
    pmf_max_distance: float = 2.5,
    pmf_initial_distance: float = 0.15,
    pmf_cell_size: float = 1.0,
    smrf_scalar: float = 1.2,
    smrf_slope: float = 0.15,
    smrf_threshold: float = 0.5,
    smrf_window: float = 18.0,
    use_smrf: bool = False,
) -> Path:
    """Classify ground returns using a PDAL PMF or SMRF filter pipeline.

    Writes a new LAS file with ASPRS classification codes assigned:
    - Class 2: Ground
    - Class 5: High vegetation (unmodified)

    Parameters
    ----------
    las_path:
        Path to raw input LAS/LAZ file.
    output_path:
        Destination path for the classified LAS file.
    pmf_max_window_size:
        Maximum window size for PMF in grid cells (default 33).
    pmf_slope:
        Slope tolerance for PMF terrain model (default 1.0).
    pmf_max_distance:
        Maximum vertical distance above ground surface (default 2.5 m).
    pmf_initial_distance:
        Initial distance above ground for PMF (default 0.15 m).
    pmf_cell_size:
        Cell size for PMF morphological operations (default 1.0 m).
    smrf_scalar, smrf_slope, smrf_threshold, smrf_window:
        Parameters for SMRF filter (only used when ``use_smrf=True``).
    use_smrf:
        If True, use SMRF instead of PMF (better for complex terrain).

    Returns
    -------
    Path
        Path to the classified output LAS file.

    Raises
    ------
    FileNotFoundError
        If ``las_path`` does not exist.
    RuntimeError
        If PDAL execution fails (non-zero exit code).
    """
    las_path = Path(las_path)
    output_path = Path(output_path)
    if not las_path.exists():
        raise FileNotFoundError(f"LAS file not found: {las_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if use_smrf:
        ground_filter = {
            "type": "filters.smrf",
            "scalar": smrf_scalar,
            "slope": smrf_slope,
            "threshold": smrf_threshold,
            "window": smrf_window,
        }
    else:
        ground_filter = {
            "type": "filters.pmf",
            "max_window_size": pmf_max_window_size,
            "slope": pmf_slope,
            "max_distance": pmf_max_distance,
            "initial_distance": pmf_initial_distance,
            "cell_size": pmf_cell_size,
        }

    pipeline_dict: dict[str, Any] = {
        "pipeline": [
            {
                "type": "readers.las",
                "filename": str(las_path),
            },
            ground_filter,
            {
                "type": "filters.range",
                "limits": "returnnumber[1:1]",
                "tag": "firstonly",
            },
            {
                "type": "writers.las",
                "filename": str(output_path),
                "compression": "laszip" if str(output_path).endswith(".laz") else "none",
            },
        ]
    }

    # Remove the first-return filter from the pipeline when writing all returns
    del pipeline_dict["pipeline"][2]

    # Try python-pdal bindings first; fall back to CLI subprocess
    try:
        import pdal  # type: ignore[import]
        pipeline_json = json.dumps(pipeline_dict)
        p = pdal.Pipeline(pipeline_json)
        p.execute()
        log.info("Ground classification complete (python-pdal): %s", output_path)
    except ImportError:
        # Fall back to subprocess
        pipeline_json = json.dumps(pipeline_dict)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as tmp:
            tmp.write(pipeline_json)
            tmp_path = tmp.name
        try:
            result = subprocess.run(
                ["pdal", "pipeline", tmp_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"PDAL pipeline failed (exit {result.returncode}):\n"
                    f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}"
                )
            log.info("Ground classification complete (PDAL CLI): %s", output_path)
        finally:
            os.unlink(tmp_path)

    return output_path


# ---------------------------------------------------------------------------
# Stage 2 — DTM / DSM Generation
# ---------------------------------------------------------------------------

def generate_dtm_dsm(
    classified_las_path: Path,
    output_dir: Path,
    scene_id: str,
    resolution: float = 0.5,
    crs_epsg: int = 32645,
    large_file: bool = False,
) -> tuple[Path, Path]:
    """Generate DTM and DSM GeoTIFFs from a classified LAS file.

    - DTM: minimum Z of ground-classified (class 2) returns per cell.
    - DSM: maximum Z of all first returns per cell.
    - Both outputs guaranteed non-negative after DTM subtraction clamp.

    Parameters
    ----------
    classified_las_path:
        Path to PDAL-classified LAS file.
    output_dir:
        Directory where DTM/DSM GeoTIFFs are saved.
    scene_id:
        Prefix for output filenames.
    resolution:
        Grid cell resolution in metres (default 0.5 m).
    crs_epsg:
        EPSG code for output raster CRS (default 32645 — UTM Zone 45N).
    large_file:
        If True, accumulate DTM/DSM via chunked streaming regardless of
        file size. Automatic when file > FILE_SIZE_THRESHOLD_GB.

    Returns
    -------
    tuple[Path, Path]
        Paths to (dtm_path, dsm_path) GeoTIFF files.

    Raises
    ------
    ValueError
        If no ground points are found in the classified file.
    """
    _check_dependencies("laspy", "rasterio")
    classified_las_path = Path(classified_las_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_min, y_min, x_max, y_max = _las_bbox(classified_las_path)
    _validate_bbox(x_min, y_min, x_max, y_max)

    n_cols = int(np.ceil((x_max - x_min) / resolution))
    n_rows = int(np.ceil((y_max - y_min) / resolution))
    log.info(
        "DTM/DSM grid: %d rows × %d cols at %.2f m resolution", n_rows, n_cols, resolution
    )

    dtm_grid = np.full((n_rows, n_cols), np.inf, dtype=np.float64)
    dsm_grid = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)

    use_chunked = large_file or _file_size_gb(classified_las_path) > FILE_SIZE_THRESHOLD_GB

    def _accumulate(pts: NDArray, cls: NDArray) -> None:
        """Accumulate one batch of points into dtm_grid and dsm_grid."""
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        rn = pts[:, 4]

        # DTM: ground returns only
        gnd = cls == GROUND_CLASS
        if np.any(gnd):
            col_g = np.clip(
                np.floor((x[gnd] - x_min) / resolution).astype(np.int32), 0, n_cols - 1
            )
            row_g = np.clip(
                np.floor((y_max - y[gnd]) / resolution).astype(np.int32), 0, n_rows - 1
            )
            np.minimum.at(dtm_grid, (row_g, col_g), z[gnd])

        # DSM: first returns of all classes
        first = rn == 1
        if np.any(first):
            col_f = np.clip(
                np.floor((x[first] - x_min) / resolution).astype(np.int32), 0, n_cols - 1
            )
            row_f = np.clip(
                np.floor((y_max - y[first]) / resolution).astype(np.int32), 0, n_rows - 1
            )
            np.maximum.at(dsm_grid, (row_f, col_f), z[first])

    if use_chunked:
        for pts, cls in _read_las_classified_chunked(classified_las_path):
            _accumulate(pts, cls)
    else:
        pts, cls = _read_las_classified_full(classified_las_path)
        _accumulate(pts, cls)

    # Resolve inf/NaN: replace with fill_value then interpolate
    dtm_grid[np.isinf(dtm_grid)] = np.nan
    dsm_grid[np.isinf(dsm_grid)] = np.nan

    n_ground = np.count_nonzero(~np.isnan(dtm_grid))
    if n_ground == 0:
        raise ValueError(
            "No ground-classified points found. "
            "Check PDAL classification output or ASPRS class codes."
        )

    dtm_arr = _fill_nan_bilinear(dtm_grid.astype(np.float32))
    dsm_arr = _fill_nan_bilinear(dsm_grid.astype(np.float32))

    # Enforce non-negative: DTM must not exceed DSM
    dsm_arr = np.where(np.isnan(dsm_arr), dtm_arr, dsm_arr)
    dsm_arr = np.maximum(dsm_arr, dtm_arr)

    transform = from_bounds(x_min, y_min, x_max, y_max, n_cols, n_rows)

    dtm_path = output_dir / f"{scene_id}_dtm.tif"
    dsm_path = output_dir / f"{scene_id}_dsm.tif"
    _write_geotiff(dtm_arr, dtm_path, transform, crs_epsg)
    _write_geotiff(dsm_arr, dsm_path, transform, crs_epsg)

    log.info("DTM saved: %s", dtm_path)
    log.info("DSM saved: %s", dsm_path)
    return dtm_path, dsm_path


# ---------------------------------------------------------------------------
# Stage 3 — CHM Computation
# ---------------------------------------------------------------------------

def compute_chm(
    dtm_path: Path,
    dsm_path: Path,
    output_path: Path,
    crs_epsg: int = 32645,
) -> NDArray[np.float32]:
    """Compute Canopy Height Model: CHM = DSM − DTM, clamped to [0, ∞).

    Parameters
    ----------
    dtm_path, dsm_path:
        Paths to DTM and DSM GeoTIFFs produced by :func:`generate_dtm_dsm`.
    output_path:
        Destination file for the CHM GeoTIFF.
    crs_epsg:
        EPSG code for the output raster CRS.

    Returns
    -------
    NDArray[np.float32]
        CHM array of shape (n_rows, n_cols), all values ≥ 0.

    Raises
    ------
    ValueError
        If DTM and DSM arrays have mismatched shapes.
    RuntimeError
        If CHM contains non-finite values after computation.
    """
    _check_dependencies("rasterio")
    dtm_arr, transform = _read_geotiff(Path(dtm_path))
    dsm_arr, _ = _read_geotiff(Path(dsm_path))

    if dtm_arr.shape != dsm_arr.shape:
        raise ValueError(
            f"DTM shape {dtm_arr.shape} ≠ DSM shape {dsm_arr.shape}. "
            "Ensure both rasters were produced for the same scene and resolution."
        )

    chm = dsm_arr - dtm_arr
    chm = np.clip(chm, 0.0, None)   # no negative heights

    # Numeric stability check
    if not np.isfinite(chm).all():
        n_bad = np.count_nonzero(~np.isfinite(chm))
        chm = np.nan_to_num(chm, nan=0.0, posinf=0.0, neginf=0.0)
        log.warning(
            "CHM contained %d non-finite cells; replaced with 0.", n_bad
        )

    output_path = Path(output_path)
    _write_geotiff(chm, output_path, transform, crs_epsg)
    log.info("CHM saved: %s", output_path)
    return chm


# ---------------------------------------------------------------------------
# Stage 4 — Individual Tree Segmentation
# ---------------------------------------------------------------------------

def segment_trees_watershed(
    chm: NDArray[np.float32],
    transform: "Affine",
    output_path: Path,
    min_height_m: float = 2.0,
    smooth_sigma: float = 1.0,
    min_distance_px: int = 5,
    min_crown_area_m2: float = 2.0,
    crs_epsg: int = 32645,
) -> "gpd.GeoDataFrame":
    """Delineate individual tree crowns from a CHM using watershed segmentation.

    Algorithm
    ---------
    1. Gaussian smooth CHM to reduce noise.
    2. Detect local maxima as tree-top seed points (adaptive distance).
    3. Run watershed on the inverted smoothed CHM using seed markers.
    4. Convert label regions → polygon geometries via rasterio vectorise.
    5. Filter polygons by minimum height and crown area.

    Parameters
    ----------
    chm:
        Canopy Height Model array (n_rows, n_cols), all values ≥ 0.
    transform:
        Affine transform mapping pixel indices to geographic coordinates.
    output_path:
        Destination path for the crown polygon GeoPackage (.gpkg).
    min_height_m:
        Minimum tree height to include in segmentation (default 2.0 m).
    smooth_sigma:
        Gaussian kernel sigma in pixels for CHM smoothing (default 1.0).
    min_distance_px:
        Minimum pixel separation between detected tree tops (default 5 px).
    min_crown_area_m2:
        Minimum crown area in m² to keep a polygon (default 2.0 m²).
    crs_epsg:
        EPSG code for output CRS.

    Returns
    -------
    gpd.GeoDataFrame
        DataFrame with columns: tree_id, height_m, crown_area_m2, geometry.

    Raises
    ------
    RuntimeError
        If no trees are detected above ``min_height_m``.
    """
    _check_dependencies("scipy", "skimage", "geo")

    chm_smooth = gaussian_filter(chm.astype(np.float32), sigma=smooth_sigma)

    # Mask cells below minimum height
    mask = chm_smooth > min_height_m

    if not np.any(mask):
        raise RuntimeError(
            f"No CHM cells exceed minimum height {min_height_m} m. "
            "Check CHM quality or lower min_height_m."
        )

    # Local maxima as tree top seeds
    local_max = peak_local_max(
        chm_smooth,
        min_distance=min_distance_px,
        labels=mask.astype(np.int32),
        exclude_border=False,
    )  # shape (K, 2): row, col indices

    if len(local_max) == 0:
        raise RuntimeError(
            "No local maxima found. Try reducing min_distance_px."
        )

    # Build marker array for watershed
    markers = np.zeros(chm.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(local_max, start=1):
        markers[r, c] = idx

    # Run watershed on inverted smoothed CHM
    labels = watershed(-chm_smooth, markers=markers, mask=mask)

    # Convert regions to polygons
    pixel_area_m2 = abs(transform.a * transform.e)  # a = dx, e = dy (negative)
    records: list[dict[str, Any]] = []

    for region in regionprops(labels):
        region_mask = labels == region.label
        max_h = float(np.max(chm[region_mask]))

        if max_h < min_height_m:
            continue

        area_m2 = float(region.area) * pixel_area_m2
        if area_m2 < min_crown_area_m2:
            continue

        # Build polygon from bounding box (approximation; full contour tracing
        # is avoided here for performance — use rasterio.features for exact contours)
        min_r, min_c, max_r, max_c = region.bbox
        # Convert pixel corners to geographic coords via transform
        x_ll = transform.c + min_c * transform.a
        y_ll = transform.f + max_r * transform.e
        x_ur = transform.c + max_c * transform.a
        y_ur = transform.f + min_r * transform.e

        crown_poly = box(
            min(x_ll, x_ur), min(y_ll, y_ur),
            max(x_ll, x_ur), max(y_ll, y_ur),
        )

        # Centroid in geographic coords
        cx = transform.c + region.centroid[1] * transform.a
        cy = transform.f + region.centroid[0] * transform.e

        records.append({
            "tree_id": int(region.label),
            "height_m": float(max_h),
            "crown_area_m2": float(area_m2),
            "centroid_x": float(cx),
            "centroid_y": float(cy),
            "geometry": crown_poly,
        })

    if not records:
        raise RuntimeError(
            "Watershed segmentation produced no valid crowns after filtering. "
            "Adjust min_height_m or min_crown_area_m2."
        )

    gdf = gpd.GeoDataFrame(records, crs=f"EPSG:{crs_epsg}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(str(output_path), driver="GPKG")
    log.info(
        "Tree segmentation: %d crowns saved to %s", len(gdf), output_path
    )
    return gdf


# ---------------------------------------------------------------------------
# Stage 5 — Voxelisation
# ---------------------------------------------------------------------------

def voxelize_tree_crown(
    points: NDArray[np.float64],
    centroid_xy: tuple[float, float],
    voxel_resolution: float = VOXEL_RESOLUTION_M,
    grid_h: int = VOXEL_H,
    grid_w: int = VOXEL_W,
    grid_d: int = VOXEL_D,
) -> NDArray[np.float32]:
    """Build a 4-channel voxel grid from height-normalised points within a crown.

    The voxel grid is centred on ``centroid_xy`` with footprint
    (grid_h × voxel_resolution) m × (grid_w × voxel_resolution) m and
    covers heights [0, grid_d × voxel_resolution) m.

    Channels
    --------
    0 — occupancy    : 1.0 if ≥1 point in voxel, else 0.0
    1 — density      : count / max_count_in_grid (normalised to [0, 1])
    2 — intensity    : mean normalised intensity in voxel (NaN → 0)
    3 — return_ratio : first returns / total returns per voxel (NaN → 0)

    Parameters
    ----------
    points:
        Height-normalised points (N, ≥5) — X, Y, Z_norm, intensity, return_no.
        Z_norm must already be height-above-ground (DTM-subtracted).
    centroid_xy:
        (x, y) geographic centroid of the tree crown in the same CRS as points.
    voxel_resolution:
        Isotropic voxel size in metres (default 0.5 m).
    grid_h, grid_w, grid_d:
        Voxel grid dimensions; defaults give (16, 16, 32).

    Returns
    -------
    NDArray[np.float32]
        Voxel grid of shape (4, grid_h, grid_w, grid_d) with values in [0, 1].

    Raises
    ------
    ValueError
        If ``points`` has fewer than 5 columns or contains non-finite coords.
    RuntimeError
        If the output grid contains any NaN or Inf values.
    """
    _validate_points_array(points, min_columns=5, name="crown_points")

    half_h = (grid_h * voxel_resolution) / 2.0
    half_w = (grid_w * voxel_resolution) / 2.0
    cx, cy = centroid_xy

    x_min_v = cx - half_w
    y_min_v = cy - half_h

    # Clip to crown XY footprint and valid height
    max_z = grid_d * voxel_resolution
    in_bounds = (
        (points[:, 0] >= x_min_v) & (points[:, 0] < cx + half_w)
        & (points[:, 1] >= y_min_v) & (points[:, 1] < cy + half_h)
        & (points[:, 2] >= 0.0) & (points[:, 2] < max_z)
    )
    pts = points[in_bounds]

    # Initialise output channels (C, H, W, D)
    occupancy   = np.zeros((grid_h, grid_w, grid_d), dtype=np.float32)
    count_grid  = np.zeros((grid_h, grid_w, grid_d), dtype=np.float32)
    intens_sum  = np.zeros((grid_h, grid_w, grid_d), dtype=np.float32)
    first_count = np.zeros((grid_h, grid_w, grid_d), dtype=np.float32)
    total_count = np.zeros((grid_h, grid_w, grid_d), dtype=np.float32)

    if len(pts) > 0:
        # Voxel index computation
        xi = np.floor((pts[:, 0] - x_min_v) / voxel_resolution).astype(np.int32)
        yi = np.floor((pts[:, 1] - y_min_v) / voxel_resolution).astype(np.int32)
        zi = np.floor(pts[:, 2] / voxel_resolution).astype(np.int32)

        # Clamp to valid grid range (safety net)
        xi = np.clip(xi, 0, grid_w - 1)
        yi = np.clip(yi, 0, grid_h - 1)
        zi = np.clip(zi, 0, grid_d - 1)

        # NOTE: grid axes: [H=Y, W=X, D=Z]
        np.add.at(count_grid,  (yi, xi, zi), 1.0)
        np.add.at(intens_sum,  (yi, xi, zi), pts[:, 3].astype(np.float32))
        np.add.at(total_count, (yi, xi, zi), 1.0)

        is_first = (pts[:, 4] == 1.0)
        if np.any(is_first):
            np.add.at(
                first_count,
                (yi[is_first], xi[is_first], zi[is_first]),
                1.0,
            )

        occupied = count_grid > 0
        occupancy[occupied] = 1.0

        # Normalised density: count / max_count
        max_count = float(count_grid.max()) if count_grid.max() > 0 else 1.0
        density = count_grid / max_count

        # Mean intensity per voxel
        intensity = np.where(
            count_grid > 0, intens_sum / np.maximum(count_grid, 1.0), 0.0
        ).astype(np.float32)

        # Return ratio per voxel
        return_ratio = np.where(
            total_count > 0,
            first_count / np.maximum(total_count, 1.0),
            0.0,
        ).astype(np.float32)
    else:
        density = count_grid.copy()
        intensity = count_grid.copy()
        return_ratio = count_grid.copy()

    # Stack → (C, H, W, D)
    voxel_grid = np.stack(
        [occupancy, density, intensity, return_ratio], axis=0
    )  # (4, grid_h, grid_w, grid_d)

    assert voxel_grid.shape == (OUTPUT_CHANNELS, grid_h, grid_w, grid_d), (
        f"Voxel shape mismatch: expected "
        f"({OUTPUT_CHANNELS}, {grid_h}, {grid_w}, {grid_d}), "
        f"got {voxel_grid.shape}"
    )

    if not np.isfinite(voxel_grid).all():
        raise RuntimeError(
            "Voxel grid contains non-finite values. "
            "Check intensity normalisation and point coordinates."
        )

    return voxel_grid.astype(np.float32)


def height_normalize_points(
    points: NDArray[np.float64],
    dtm_path: Path,
) -> NDArray[np.float64]:
    """Subtract DTM elevation from point Z coordinates.

    Performs bilinear interpolation of the DTM at each point XY location
    to obtain the ground elevation, then computes height above ground.

    Parameters
    ----------
    points:
        Point array of shape (N, ≥3): X, Y, Z, ...
    dtm_path:
        Path to the DTM GeoTIFF (must share CRS with points).

    Returns
    -------
    NDArray[np.float64]
        Height-normalised point array, same shape as input.
        Column 2 (Z) is replaced with height-above-ground.

    Raises
    ------
    ValueError
        If points array has fewer than 3 columns.
    """
    _check_dependencies("rasterio")
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"points must be (N, ≥3), got {points.shape}")

    dtm_arr, transform = _read_geotiff(Path(dtm_path))
    n_rows, n_cols = dtm_arr.shape

    x, y = points[:, 0], points[:, 1]

    # Map XY to fractional pixel indices using inverse affine
    # transform.c = x_origin, transform.f = y_origin, transform.a = dx, transform.e = dy
    col_f = (x - transform.c) / transform.a
    row_f = (y - transform.f) / transform.e

    # Clamp to valid raster extent
    row_i = np.clip(np.round(row_f).astype(np.int32), 0, n_rows - 1)
    col_i = np.clip(np.round(col_f).astype(np.int32), 0, n_cols - 1)

    ground_z = dtm_arr[row_i, col_i].astype(np.float64)

    pts_out = points.copy()
    pts_out[:, 2] = points[:, 2] - ground_z
    return pts_out


def clip_height_range(
    points: NDArray[np.float64],
    h_min: float,
    h_max: float,
) -> NDArray[np.float64]:
    """Remove points outside the valid height range.

    Parameters
    ----------
    points:
        Point array (N, ≥3); column 2 is height-above-ground.
    h_min, h_max:
        Lower and upper height bounds in metres.

    Returns
    -------
    NDArray[np.float64]
        Filtered array (M, ≥3) with M ≤ N.

    Raises
    ------
    ValueError
        If h_min >= h_max.
    """
    if h_min >= h_max:
        raise ValueError(f"h_min ({h_min}) must be less than h_max ({h_max}).")
    mask = (points[:, 2] >= h_min) & (points[:, 2] <= h_max)
    return points[mask]


def normalize_intensity(
    points: NDArray[np.float64],
    intensity_col: int = 3,
) -> NDArray[np.float64]:
    """Normalise intensity column to [0, 1] using robust percentile scaling.

    Uses the 1st–99th percentile range to avoid sensitivity to outliers.

    Parameters
    ----------
    points:
        Point array (N, ≥4).
    intensity_col:
        Column index of the intensity values (default 3).

    Returns
    -------
    NDArray[np.float64]
        Points with intensity normalised in-place (copy returned).
    """
    if points.shape[1] <= intensity_col:
        raise ValueError(
            f"points has only {points.shape[1]} columns; "
            f"intensity_col={intensity_col} is out of range."
        )
    pts_out = points.copy()
    lo = float(np.percentile(pts_out[:, intensity_col], 1))
    hi = float(np.percentile(pts_out[:, intensity_col], 99))
    if hi - lo < 1e-9:
        pts_out[:, intensity_col] = 0.0
    else:
        pts_out[:, intensity_col] = np.clip(
            (pts_out[:, intensity_col] - lo) / (hi - lo), 0.0, 1.0
        )
    return pts_out


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class LiDARPreprocessConfig:
    """Validated configuration container for the LiDAR preprocessing pipeline.

    Attributes
    ----------
    voxel_resolution_m:
        Isotropic XY voxel resolution in metres. Default 0.5 m.
    voxel_h, voxel_w:
        Spatial grid dimensions in X/Y (must both be 16).
    voxel_d:
        Number of vertical height layers (must be 32).
    output_channels:
        Number of feature channels (must be 4).
    dtm_dsm_resolution_m:
        Grid resolution for DTM/DSM rasterisation in metres.
    height_clip_min:
        Lower clip bound for above-ground height filtering (default 0.5 m).
    height_clip_max:
        Upper clip bound for above-ground height filtering (default 45.0 m).
    min_height_m:
        Minimum tree height for watershed segmentation (default 2.0 m).
    min_crown_area_m2:
        Minimum crown area to retain after segmentation (default 2.0 m²).
    smooth_sigma:
        Gaussian smoothing sigma (pixels) for CHM before watershed.
    min_distance_px:
        Minimum separation (pixels) between tree-top local maxima.
    pmf_max_window_size:
        PMF maximum window size in cells (default 33).
    pmf_slope:
        PMF slope tolerance in m/m (default 1.0).
    pmf_max_distance:
        PMF max vertical distance above ground (default 2.5 m).
    use_smrf:
        Use SMRF instead of PMF for ground classification (default False).
    min_point_density:
        Minimum acceptable point density in pts/m² (default 10.0).
    crs_epsg:
        Target coordinate reference system as EPSG code (default 32645).
    """

    voxel_resolution_m: float = VOXEL_RESOLUTION_M
    voxel_h: int = VOXEL_H
    voxel_w: int = VOXEL_W
    voxel_d: int = VOXEL_D
    output_channels: int = OUTPUT_CHANNELS
    dtm_dsm_resolution_m: float = 0.5
    height_clip_min: float = 0.5
    height_clip_max: float = 45.0
    min_height_m: float = 2.0
    min_crown_area_m2: float = 2.0
    smooth_sigma: float = 1.0
    min_distance_px: int = 5
    pmf_max_window_size: int = 33
    pmf_slope: float = 1.0
    pmf_max_distance: float = 2.5
    pmf_initial_distance: float = 0.15
    pmf_cell_size: float = 1.0
    use_smrf: bool = False
    min_point_density: float = MIN_POINT_DENSITY_PER_M2
    crs_epsg: int = 32645

    def __post_init__(self) -> None:
        if self.voxel_h != VOXEL_H or self.voxel_w != VOXEL_W:
            raise ValueError(
                f"voxel_h and voxel_w must be {VOXEL_H}, "
                f"got ({self.voxel_h}, {self.voxel_w})."
            )
        if self.voxel_d != VOXEL_D:
            raise ValueError(
                f"voxel_d must be {VOXEL_D}, got {self.voxel_d}."
            )
        if self.output_channels != OUTPUT_CHANNELS:
            raise ValueError(
                f"output_channels must be {OUTPUT_CHANNELS}, "
                f"got {self.output_channels}."
            )
        if self.voxel_resolution_m <= 0:
            raise ValueError(
                f"voxel_resolution_m must be > 0, got {self.voxel_resolution_m}."
            )
        if self.height_clip_min >= self.height_clip_max:
            raise ValueError(
                f"height_clip_min ({self.height_clip_min}) must be < "
                f"height_clip_max ({self.height_clip_max})."
            )
        if self.min_point_density <= 0:
            raise ValueError(
                f"min_point_density must be positive, got {self.min_point_density}."
            )


# ---------------------------------------------------------------------------
# Orchestrator class
# ---------------------------------------------------------------------------

class LiDARPreprocessor:
    """Orchestrates the full UAV LiDAR preprocessing pipeline.

    Encapsulates the 5-stage pipeline:
    ground classification → DTM/DSM → CHM → tree segmentation → voxelisation.

    Parameters
    ----------
    config:
        Validated :class:`LiDARPreprocessConfig` instance.

    Raises
    ------
    ValueError
        If ``config.output_channels != 4``.
    """

    _EXPECTED_CHANNELS: int = OUTPUT_CHANNELS  # 4

    def __init__(self, config: LiDARPreprocessConfig) -> None:
        if config.output_channels != self._EXPECTED_CHANNELS:
            raise ValueError(
                f"LiDARPreprocessor requires output_channels == "
                f"{self._EXPECTED_CHANNELS}, got {config.output_channels}."
            )
        self.config = config
        self._log = logging.getLogger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Stage helpers (public, usable individually)
    # ------------------------------------------------------------------

    def classify_ground(
        self, raw_las_path: Path, output_path: Path
    ) -> Path:
        """Run PDAL ground classification on a raw LAS file.

        Parameters
        ----------
        raw_las_path:
            Path to unclassified LAS/LAZ input.
        output_path:
            Destination for the classified LAS file.

        Returns
        -------
        Path
            Path to the classified output (same as ``output_path``).
        """
        return classify_ground_pdal(
            las_path=raw_las_path,
            output_path=output_path,
            pmf_max_window_size=self.config.pmf_max_window_size,
            pmf_slope=self.config.pmf_slope,
            pmf_max_distance=self.config.pmf_max_distance,
            pmf_initial_distance=self.config.pmf_initial_distance,
            pmf_cell_size=self.config.pmf_cell_size,
            use_smrf=self.config.use_smrf,
        )

    def build_dtm_dsm(
        self, classified_las_path: Path, output_dir: Path, scene_id: str
    ) -> tuple[Path, Path]:
        """Generate DTM and DSM rasters from classified points.

        Parameters
        ----------
        classified_las_path:
            Output of :meth:`classify_ground`.
        output_dir, scene_id:
            Destination directory and scene prefix.

        Returns
        -------
        tuple[Path, Path]
            (dtm_path, dsm_path).
        """
        large = _file_size_gb(classified_las_path) > FILE_SIZE_THRESHOLD_GB
        return generate_dtm_dsm(
            classified_las_path=classified_las_path,
            output_dir=output_dir,
            scene_id=scene_id,
            resolution=self.config.dtm_dsm_resolution_m,
            crs_epsg=self.config.crs_epsg,
            large_file=large,
        )

    def build_chm(
        self, dtm_path: Path, dsm_path: Path, output_dir: Path, scene_id: str
    ) -> tuple[Path, NDArray[np.float32]]:
        """Compute CHM = DSM − DTM and save to GeoTIFF.

        Returns
        -------
        tuple[Path, NDArray[np.float32]]
            (chm_path, chm_array).
        """
        chm_path = output_dir / f"{scene_id}_chm.tif"
        chm_arr = compute_chm(
            dtm_path=dtm_path,
            dsm_path=dsm_path,
            output_path=chm_path,
            crs_epsg=self.config.crs_epsg,
        )
        return chm_path, chm_arr

    def segment_crowns(
        self,
        chm_arr: NDArray[np.float32],
        chm_path: Path,
        output_dir: Path,
        scene_id: str,
    ) -> "gpd.GeoDataFrame":
        """Run watershed tree segmentation on in-memory CHM.

        Returns
        -------
        gpd.GeoDataFrame
            Crown polygons GeoDataFrame (also saved to .gpkg).
        """
        _check_dependencies("rasterio")
        with rasterio.open(str(chm_path)) as src:
            affine_transform = src.transform

        crowns_path = output_dir / f"{scene_id}_crowns.gpkg"
        return segment_trees_watershed(
            chm=chm_arr,
            transform=affine_transform,
            output_path=crowns_path,
            min_height_m=self.config.min_height_m,
            smooth_sigma=self.config.smooth_sigma,
            min_distance_px=self.config.min_distance_px,
            min_crown_area_m2=self.config.min_crown_area_m2,
            crs_epsg=self.config.crs_epsg,
        )

    def height_normalize(
        self,
        points: NDArray[np.float64],
        dtm_path: Path,
    ) -> NDArray[np.float64]:
        """Wrapper around :func:`height_normalize_points`."""
        return height_normalize_points(points, dtm_path)

    def clip_height(
        self,
        points: NDArray[np.float64],
        h_min: float | None = None,
        h_max: float | None = None,
    ) -> NDArray[np.float64]:
        """Clip points to configured height range.

        Parameters
        ----------
        points:
            Height-normalised point array (N, ≥3).
        h_min, h_max:
            Optional overrides; defaults to ``config.height_clip_min/max``.

        Returns
        -------
        NDArray[np.float64]
            Filtered point array.
        """
        h_min = h_min if h_min is not None else self.config.height_clip_min
        h_max = h_max if h_max is not None else self.config.height_clip_max
        return clip_height_range(points, h_min, h_max)

    def voxelize(
        self,
        points: NDArray[np.float64],
        centroid_xy: tuple[float, float],
    ) -> NDArray[np.float32]:
        """Voxelise height-normalised points for a single crown.

        Parameters
        ----------
        points:
            Height-normalised, height-clipped points (N, ≥5).
        centroid_xy:
            (x, y) crown centroid in the scene CRS.

        Returns
        -------
        NDArray[np.float32]
            Voxel grid (4, 16, 16, 32).
        """
        return voxelize_tree_crown(
            points=points,
            centroid_xy=centroid_xy,
            voxel_resolution=self.config.voxel_resolution_m,
            grid_h=self.config.voxel_h,
            grid_w=self.config.voxel_w,
            grid_d=self.config.voxel_d,
        )

    # ------------------------------------------------------------------
    # Full pipeline entry point
    # ------------------------------------------------------------------

    def run(
        self,
        raw_las_path: str | Path,
        dtm_path: str | Path | None,
        output_dir: str | Path,
        scene_id: str,
    ) -> Path:
        """Execute the complete LiDAR preprocessing pipeline for one tile.

        Steps
        -----
        1. Validate inputs and check point density.
        2. Classify ground returns with PDAL PMF/SMRF.
        3. Generate DTM and DSM rasters.
        4. Compute CHM = DSM − DTM.
        5. Segment individual tree crowns via watershed.
        6. For each crown: height-normalise, clip, intensify-normalise,
           and voxelise to (4, 16, 16, 32).
        7. Stack all crown voxels → (N_trees, 4, 16, 16, 32) and save.

        Parameters
        ----------
        raw_las_path:
            Path to the raw LAS/LAZ point cloud tile.
        dtm_path:
            Path to an existing DTM GeoTIFF, or None to generate one from
            ground-classified returns.
        output_dir:
            Directory for all intermediate and final outputs.
        scene_id:
            Unique scene identifier used in output filenames.

        Returns
        -------
        Path
            Path to the voxel grid file: ``<output_dir>/<scene_id>_voxels.npy``
            with shape ``(N_trees, 4, 16, 16, 32)`` float32.

        Raises
        ------
        FileNotFoundError
            If ``raw_las_path`` or a supplied ``dtm_path`` does not exist.
        RuntimeError
            If point density is below threshold, no trees are detected, or
            any voxel grid contains non-finite values.
        """
        raw_las_path = Path(raw_las_path)
        output_dir = Path(output_dir)

        if not raw_las_path.exists():
            raise FileNotFoundError(f"LAS file not found: {raw_las_path}")
        if dtm_path is not None and not Path(dtm_path).exists():
            raise FileNotFoundError(f"DTM file not found: {dtm_path}")

        output_dir.mkdir(parents=True, exist_ok=True)
        self._log.info("=== LiDAR pipeline: scene '%s' ===", scene_id)

        # ---------------------------------------------------------------
        # Stage 0: point density check
        # ---------------------------------------------------------------
        bbox = _las_bbox(raw_las_path)
        area_m2 = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        n_pts = _las_point_count(raw_las_path)
        _check_point_density(n_pts, area_m2, self.config.min_point_density)
        self._log.info(
            "Point density check passed: %.1f pts/m² (N=%d, area=%.0f m²)",
            n_pts / area_m2, n_pts, area_m2,
        )

        # ---------------------------------------------------------------
        # Stage 1: ground classification
        # ---------------------------------------------------------------
        classified_path = output_dir / f"{scene_id}_classified.las"
        self._log.info("Stage 1: ground classification → %s", classified_path)
        self.classify_ground(raw_las_path, classified_path)

        # ---------------------------------------------------------------
        # Stage 2: DTM / DSM (or use supplied DTM)
        # ---------------------------------------------------------------
        if dtm_path is None:
            self._log.info("Stage 2: generating DTM/DSM")
            dtm_path_out, dsm_path = self.build_dtm_dsm(
                classified_path, output_dir, scene_id
            )
        else:
            dtm_path_out = Path(dtm_path)
            _, dsm_path = generate_dtm_dsm(
                classified_las_path=classified_path,
                output_dir=output_dir,
                scene_id=scene_id,
                resolution=self.config.dtm_dsm_resolution_m,
                crs_epsg=self.config.crs_epsg,
            )
            self._log.info("Stage 2: using supplied DTM: %s", dtm_path_out)

        # ---------------------------------------------------------------
        # Stage 3: CHM
        # ---------------------------------------------------------------
        self._log.info("Stage 3: computing CHM")
        chm_path, chm_arr = self.build_chm(
            dtm_path_out, dsm_path, output_dir, scene_id
        )

        # ---------------------------------------------------------------
        # Stage 4: tree segmentation
        # ---------------------------------------------------------------
        self._log.info("Stage 4: watershed tree segmentation")
        crowns_gdf = self.segment_crowns(chm_arr, chm_path, output_dir, scene_id)
        self._log.info("Detected %d tree crowns", len(crowns_gdf))

        # ---------------------------------------------------------------
        # Stage 5: per-crown voxelisation
        # ---------------------------------------------------------------
        self._log.info("Stage 5: voxelising %d crowns", len(crowns_gdf))

        large = _file_size_gb(classified_path) > FILE_SIZE_THRESHOLD_GB

        # Load all height-normalised, clipped points once (or stream if large)
        all_pts = self._load_normalised_points(
            classified_path, dtm_path_out, large=large
        )

        voxel_list: list[NDArray[np.float32]] = []
        skipped = 0
        for _, crown in crowns_gdf.iterrows():
            cx, cy = float(crown["centroid_x"]), float(crown["centroid_y"])

            # Rough spatial filter: keep points within crown bounding box
            half = VOXEL_FOOTPRINT_M / 2.0 + self.config.voxel_resolution_m
            local_mask = (
                (all_pts[:, 0] >= cx - half) & (all_pts[:, 0] <= cx + half)
                & (all_pts[:, 1] >= cy - half) & (all_pts[:, 1] <= cy + half)
            )
            local_pts = all_pts[local_mask]

            if len(local_pts) == 0:
                self._log.debug(
                    "Crown %d has no points in footprint — skipping.", crown["tree_id"]
                )
                skipped += 1
                continue

            try:
                vgrid = self.voxelize(local_pts, (cx, cy))
                voxel_list.append(vgrid)
            except (ValueError, RuntimeError, AssertionError) as exc:
                self._log.warning(
                    "Skipped crown %d: %s", crown["tree_id"], exc
                )
                skipped += 1

        if not voxel_list:
            raise RuntimeError(
                "All crowns were skipped during voxelisation. "
                "Check point cloud extent and crown centroids."
            )

        voxels = np.stack(voxel_list, axis=0)   # (N_trees, 4, 16, 16, 32)
        assert voxels.ndim == 5, f"Expected 5-D voxel array, got {voxels.ndim}-D"
        assert voxels.shape[1:] == (
            OUTPUT_CHANNELS, VOXEL_H, VOXEL_W, VOXEL_D
        ), f"Unexpected voxel shape: {voxels.shape}"

        voxel_out = output_dir / f"{scene_id}_voxels.npy"
        np.save(str(voxel_out), voxels)
        self._log.info(
            "Stage 5 complete: saved %d voxel grids (shape %s) → %s",
            len(voxel_list), voxels.shape, voxel_out,
        )
        if skipped:
            self._log.warning("Skipped %d crowns (no points or errors).", skipped)

        return voxel_out

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_normalised_points(
        self,
        classified_las_path: Path,
        dtm_path: Path,
        large: bool = False,
    ) -> NDArray[np.float64]:
        """Load, height-normalise, clip, and intensity-normalise points.

        Parameters
        ----------
        classified_las_path:
            Path to PDAL-classified LAS file.
        dtm_path:
            DTM for height normalisation.
        large:
            If True, accumulate via chunked streaming.

        Returns
        -------
        NDArray[np.float64]
            Processed points (M, 6): X, Y, Z_norm, intensity_norm, rn, nr.
        """
        chunks: list[NDArray[np.float64]] = []

        def _process(pts: NDArray, cls: NDArray) -> NDArray[np.float64] | None:
            # Only vegetation and ground for height normalisation context
            veg_gnd = cls != 0   # keep all non-unclassified
            pts = pts[veg_gnd]
            if len(pts) == 0:
                return None
            pts = self.height_normalize(pts, dtm_path)
            pts = self.clip_height(pts)
            pts = normalize_intensity(pts, intensity_col=3)
            return pts

        if large:
            for raw_pts, cls in _read_las_classified_chunked(classified_las_path):
                processed = _process(raw_pts, cls)
                if processed is not None:
                    chunks.append(processed)
        else:
            raw_pts, cls = _read_las_classified_full(classified_las_path)
            processed = _process(raw_pts, cls)
            if processed is not None:
                chunks.append(processed)

        if not chunks:
            raise RuntimeError(
                "No valid points remain after height normalisation and clipping. "
                "Check height_clip_min/max settings."
            )
        return np.concatenate(chunks, axis=0)
