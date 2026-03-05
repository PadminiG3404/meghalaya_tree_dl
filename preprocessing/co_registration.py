"""
co_registration.py
==================
Spatial co-registration of hyperspectral rasters with LiDAR voxel grids.

Responsibilities
----------------
- CRS unification to a configurable target EPSG (default: 32645 / UTM 45N)
- Sub-pixel affine alignment between HS and LiDAR footprints
- Resampling of LiDAR voxel columns to match HS pixel grid
- Bounding-box intersection and crop to common spatial extent
- Per-sample coordinate export for spatially-aware train/val/test splitting

NOTE: Implementation pending — awaiting module instruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class CoRegistrationConfig:
    """Validated configuration container for spatial co-registration.

    Attributes
    ----------
    epsg_target:
        EPSG code of the common projected CRS.
        Default ``32645`` = WGS 84 / UTM Zone 45N (Meghalaya).
    resampling:
        Rasterio resampling algorithm used when reprojecting LiDAR grids
        to match hyperspectral pixel resolution.
        Supported: ``"bilinear"`` | ``"nearest"`` | ``"cubic"``.
    alignment_tolerance_m:
        Maximum allowable spatial misalignment in metres after registration.
        Raises ``RuntimeError`` if exceeded.
    """

    epsg_target: int = 32645
    resampling: str = "bilinear"
    alignment_tolerance_m: float = 0.25


class CoRegistration:
    """Co-registration manager aligning hyperspectral and LiDAR spatial grids.

    Parameters
    ----------
    config:
        Validated :class:`CoRegistrationConfig` instance.

    Raises
    ------
    ValueError
        If ``config.resampling`` is not a recognised Rasterio strategy.
    """

    SUPPORTED_RESAMPLING: frozenset[str] = frozenset(
        {"bilinear", "nearest", "cubic", "average", "lanczos"}
    )

    def __init__(self, config: CoRegistrationConfig) -> None:
        raise NotImplementedError(
            "CoRegistration: awaiting implementation instruction."
        )

    # ------------------------------------------------------------------
    def reproject_to_target_crs(
        self,
        src_path: str | Path,
        dst_path: str | Path,
    ) -> Path:
        """Reproject a raster or voxel grid to the target CRS.

        Parameters
        ----------
        src_path:
            Source raster (GeoTIFF) path.
        dst_path:
            Output path for the reprojected raster.

        Returns
        -------
        Path
            Path to the reprojected output file.

        Raises
        ------
        FileNotFoundError
            If ``src_path`` does not exist.
        RuntimeError
            If the post-registration alignment exceeds
            ``config.alignment_tolerance_m``.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    def compute_common_extent(
        self,
        hs_path: str | Path,
        lidar_voxel_path: str | Path,
    ) -> tuple[float, float, float, float]:
        """Compute the intersection bounding box of two co-registered rasters.

        Parameters
        ----------
        hs_path:
            Path to the hyperspectral GeoTIFF (already reprojected).
        lidar_voxel_path:
            Path to the LiDAR voxel GeoTIFF footprint (already reprojected).

        Returns
        -------
        tuple[float, float, float, float]
            ``(x_min, y_min, x_max, y_max)`` in the target CRS units (metres).
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    def align_grids(
        self,
        hs_path: str | Path,
        lidar_voxel_path: str | Path,
        output_dir: str | Path,
        scene_id: str,
    ) -> tuple[Path, Path]:
        """Crop and align both rasters to their common spatial extent.

        After this step each pixel in the hyperspectral output corresponds
        spatially to exactly one LiDAR voxel column.

        Parameters
        ----------
        hs_path:
            Path to the reprojected hyperspectral raster.
        lidar_voxel_path:
            Path to the reprojected LiDAR voxel raster.
        output_dir:
            Directory where aligned outputs are saved.
        scene_id:
            Unique identifier for output naming.

        Returns
        -------
        tuple[Path, Path]
            Paths to the aligned ``(hyperspectral, lidar)`` outputs.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    def export_spatial_coords(
        self,
        aligned_hs_path: str | Path,
    ) -> NDArray[np.float64]:
        """Export per-pixel spatial coordinates (easting, northing) in metres.

        Used downstream by :mod:`training.spatial_split` to ensure
        spatially independent train/val/test partitions.

        Parameters
        ----------
        aligned_hs_path:
            Path to the aligned hyperspectral raster.

        Returns
        -------
        NDArray[np.float64]
            Array of shape ``(H * W, 2)`` — columns: easting, northing.
        """
        raise NotImplementedError
