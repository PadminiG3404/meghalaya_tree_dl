"""
hdf5_dataset.py
===============
PyTorch Dataset backed by HDF5 files for paired hyperspectral + LiDAR samples.

Expected HDF5 schema
--------------------
/hyperspectral   (N, 34, 32, 32)   float32
/lidar           (N, C, 16, 16, 32) float32
/species_label   (N,)               int64
/height          (N,)               float32
/crown_area      (N,)               float32
/agb             (N,)               float32
/spatial_coords  (N, 2)             float64  — (easting, northing) in metres

NOTE: Implementation pending — awaiting module instruction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class MeghalayaHDF5Dataset(Dataset):
    """PyTorch Dataset that streams paired hyperspectral / LiDAR samples from HDF5.

    Parameters
    ----------
    hdf5_path:
        Path to the pre-processed HDF5 file (train / val / test split).
    augment:
        Whether to apply on-the-fly spatial augmentations (flip, rotate).
        Must be ``False`` for validation and test splits.
    cache_in_memory:
        If ``True``, load the entire dataset into RAM on construction.
        Use only when RAM capacity permits.
    device:
        Torch device string for optional pre-loading (``"cpu"`` or ``"cuda"``).

    Raises
    ------
    FileNotFoundError
        If ``hdf5_path`` does not exist.
    KeyError
        If any expected HDF5 dataset key is missing.
    AssertionError
        If tensor shapes deviate from the expected schema.
    """

    # ------------------------------------------------------------------ #
    # Expected tensor shapes (excluding batch dimension)                  #
    # ------------------------------------------------------------------ #
    _REQUIRED_KEYS = (
        "hs_patch", "lidar_voxel", "species_label",
        "height", "crown_area", "agb", "tree_id", "x", "y",
    )
    _HS_SHAPE:    tuple = (34, 32, 32)
    _LIDAR_SHAPE: tuple = (4, 16, 16, 32)

    def __init__(
        self,
        hdf5_path: str | Path,
        augment: bool = False,
        cache_in_memory: bool = False,
    ) -> None:
        self.hdf5_path = Path(hdf5_path)
        if not self.hdf5_path.exists():
            raise FileNotFoundError(f"HDF5 split not found: {self.hdf5_path}")

        self.augment = augment

        # Validate keys and cache length without keeping file open
        with h5py.File(self.hdf5_path, "r") as f:
            missing = [k for k in self._REQUIRED_KEYS if k not in f]
            if missing:
                raise KeyError(f"Missing HDF5 keys: {missing}")
            self._length: int = len(f["species_label"])

            if cache_in_memory:
                self._cache = {k: f[k][:] for k in self._REQUIRED_KEYS}
            else:
                self._cache = None

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._length

    # ------------------------------------------------------------------
    def _augment(self, hs: np.ndarray, lidar: np.ndarray):
        """Random flip + 90-deg rotation applied identically to both modalities."""
        import random
        k = random.randint(0, 3)
        if k:
            hs    = np.rot90(hs,    k, axes=(1, 2))
            lidar = np.rot90(lidar, k, axes=(1, 2))
        if random.random() > 0.5:
            hs    = np.flip(hs,    axis=1)
            lidar = np.flip(lidar, axis=1)
        if random.random() > 0.5:
            hs    = np.flip(hs,    axis=2)
            lidar = np.flip(lidar, axis=2)
        return np.ascontiguousarray(hs), np.ascontiguousarray(lidar)

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> dict:
        """Return a single sample.

        Returns
        -------
        dict
            ``hs_patch``      — Tensor (34, 32, 32)       float32
            ``lidar_voxel``   — Tensor (4, 16, 16, 32)    float32
            ``species_label`` — Tensor scalar              int64
            ``height``        — Tensor scalar              float32
            ``crown_area``    — Tensor scalar              float32
            ``agb``           — Tensor scalar              float32
            ``tree_id``       — Tensor scalar              int64
            ``x``             — Tensor scalar              float64
            ``y``             — Tensor scalar              float64
        """
        if self._cache is not None:
            hs    = self._cache["hs_patch"][idx]
            lidar = self._cache["lidar_voxel"][idx]
            spec  = self._cache["species_label"][idx]
            h     = self._cache["height"][idx]
            ca    = self._cache["crown_area"][idx]
            agb   = self._cache["agb"][idx]
            tid   = self._cache["tree_id"][idx]
            x     = self._cache["x"][idx]
            y     = self._cache["y"][idx]
        else:
            with h5py.File(self.hdf5_path, "r") as f:
                hs    = f["hs_patch"][idx]
                lidar = f["lidar_voxel"][idx]
                spec  = f["species_label"][idx]
                h     = f["height"][idx]
                ca    = f["crown_area"][idx]
                agb   = f["agb"][idx]
                tid   = f["tree_id"][idx]
                x     = f["x"][idx]
                y     = f["y"][idx]

        if self.augment:
            hs, lidar = self._augment(hs, lidar)

        assert hs.shape    == self._HS_SHAPE,    f"hs_patch shape mismatch: {hs.shape}"
        assert lidar.shape == self._LIDAR_SHAPE, f"lidar_voxel shape mismatch: {lidar.shape}"

        return {
            "hs_patch":      torch.from_numpy(hs.copy()),
            "lidar_voxel":   torch.from_numpy(lidar.copy()),
            "species_label": torch.tensor(int(spec),  dtype=torch.int64),
            "height":        torch.tensor(float(h),   dtype=torch.float32),
            "crown_area":    torch.tensor(float(ca),  dtype=torch.float32),
            "agb":           torch.tensor(float(agb), dtype=torch.float32),
            "tree_id":       torch.tensor(int(tid),   dtype=torch.int64),
            "x":             torch.tensor(float(x),   dtype=torch.float64),
            "y":             torch.tensor(float(y),   dtype=torch.float64),
        }
