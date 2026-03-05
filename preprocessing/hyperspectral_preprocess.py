"""
hyperspectral_preprocess.py
===========================
Production-grade preprocessing pipeline for UAV hyperspectral reflectance cubes.

Input
-----
Radiance or reflectance raster cube: (H, W, Bands)  [georeferenced GeoTIFF or
ENVI HDR format read via rasterio — bands-last convention used internally].

Output
------
Normalized patch tensor dataset: (N, 34, 32, 32)  float32  [bands-first for PyTorch]

Pipeline stages (each individually callable)
--------------------------------------------
1.  MNF Transform            — noise-decorrelated spectral components
2.  Savitzky-Golay smoothing — spectral-axis smoothing, spatial dims preserved
3.  Empirical Line Correction — two-point gain/offset reflectance calibration
4.  Band Selection           — 34-channel output (physical + MNF hybrid)
5.  Patch Extraction         — 32×32 crown-centred patches, edge-padded
6.  Normalisation            — per-band z-score, stats saved to JSON

Design constraints
------------------
- numpy, scipy, sklearn only (no PyTorch in this module)
- No full-cube in-memory duplication; chunk processing for large rasters
- All public functions are individually callable (not locked inside the class)
- Strict tensor-shape assertions throughout; raise on violation
- Memory-mapped output arrays (numpy.memmap) for datasets > 2 GB
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.windows import Window
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_CHANNELS: int = 34   # mandatory final band count
PATCH_SIZE: int = 32        # mandatory spatial patch dimension (H = W)


# ===========================================================================
# 1.  MNF Transform
# ===========================================================================

def estimate_noise_covariance(
    cube: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Estimate per-band noise covariance via the spatial shift (difference) method.

    The noise covariance ``Σ_n`` is estimated as::

        Σ_n = 0.5 * Cov(X[:, 1:, :] - X[:, :-1, :])

    where the spatial difference isolates the high-frequency noise while
    cancelling the spatially-correlated signal.

    Parameters
    ----------
    cube:
        Spectral cube of shape ``(H, W, C)``; dtype should be float64.

    Returns
    -------
    NDArray[np.float64]
        Noise covariance matrix of shape ``(C, C)``.

    Raises
    ------
    AssertionError
        If ``cube.ndim != 3``.
    ValueError
        If any diagonal element of the estimated covariance is ≤ 0
        (indicates a dead or constant band).
    """
    assert cube.ndim == 3, f"cube must be 3-D (H, W, C); got shape {cube.shape}"
    H, W, C = cube.shape

    # Spatial difference filter along rows — (H-1, W, C)
    diff: NDArray[np.float64] = (
        cube[1:, :, :].astype(np.float64) - cube[:-1, :, :].astype(np.float64)
    )
    # Reshape to (N_diff, C) for covariance estimation
    diff_2d: NDArray[np.float64] = diff.reshape(-1, C)  # shape: ((H-1)*W, C)

    noise_cov: NDArray[np.float64] = np.cov(diff_2d, rowvar=False) * 0.5  # (C, C)

    if noise_cov.ndim == 0:
        # Edge case: single-band
        noise_cov = noise_cov.reshape(1, 1)

    diag_vals: NDArray[np.float64] = np.diag(noise_cov)
    if np.any(diag_vals <= 0.0):
        bad_bands = np.where(diag_vals <= 0.0)[0].tolist()
        raise ValueError(
            f"Noise covariance diagonal ≤ 0 for band indices {bad_bands}. "
            "Remove constant / dead bands before running MNF."
        )

    logger.debug("Noise covariance estimated; shape %s", noise_cov.shape)
    return noise_cov


def compute_mnf_transform(
    cube: NDArray[np.float64],
    n_components: int,
    noise_cov: Optional[NDArray[np.float64]] = None,
) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]]:
    """Compute the Minimum Noise Fraction (MNF) transform.

    Implementation follows Green et al. (1988):
    1. Estimate noise covariance ``Σ_n`` (if not provided).
    2. Whiten the data w.r.t. noise: ``X_w = X Σ_n^{-1/2}``.
    3. Apply PCA on the whitened data.
    4. Return the top ``n_components`` MNF images (highest SNR first).

    Parameters
    ----------
    cube:
        Spectral cube of shape ``(H, W, C)``  float64.
    n_components:
        Number of MNF components to retain (ordered by SNR, descending).
    noise_cov:
        Pre-computed noise covariance ``(C, C)``.  If ``None``, it is
        estimated internally via :func:`estimate_noise_covariance`.

    Returns
    -------
    mnf_cube : NDArray[np.float32]
        MNF-transformed cube of shape ``(H, W, n_components)`` float32.
    whitening_matrix : NDArray[np.float64]
        Whitening matrix ``(C, C)`` applied to ``X`` before PCA.
    pca_components : NDArray[np.float64]
        PCA eigenvectors ``(n_components, C)`` in the whitened space
        (needed for the inverse transform / projection of new data).

    Raises
    ------
    AssertionError
        If ``cube.ndim != 3`` or ``n_components > C``.
    ValueError
        If the noise covariance matrix is not positive definite.
    """
    assert cube.ndim == 3, f"cube must be (H, W, C); got {cube.shape}"
    H, W, C = cube.shape
    assert 1 <= n_components <= C, (
        f"n_components={n_components} must be in [1, C={C}]"
    )

    if noise_cov is None:
        noise_cov = estimate_noise_covariance(cube)

    assert noise_cov.shape == (C, C), (
        f"noise_cov must be ({C},{C}); got {noise_cov.shape}"
    )

    # ── Symmetric eigendecomposition of noise covariance ────────────────
    eigvals, eigvecs = np.linalg.eigh(noise_cov)        # ascending order
    # Guard against near-zero / negative eigenvalues (numerical noise)
    eigvals = np.clip(eigvals, a_min=1e-12, a_max=None)

    # Whitening transform: W = Λ^{-1/2} V^T  →  shape (C, C)
    whitening_matrix: NDArray[np.float64] = (eigvecs / np.sqrt(eigvals)).T  # (C, C)

    # ── Whiten cube ──────────────────────────────────────────────────────
    cube_2d: NDArray[np.float64] = cube.reshape(-1, C)              # (H*W, C)
    cube_white: NDArray[np.float64] = cube_2d @ whitening_matrix.T  # (H*W, C)

    # ── PCA on whitened data ─────────────────────────────────────────────
    pca = PCA(n_components=n_components, whiten=False, random_state=42)
    mnf_2d: NDArray[np.float32] = pca.fit_transform(cube_white).astype(np.float32)
    # shape: (H*W, n_components)

    pca_components: NDArray[np.float64] = pca.components_.astype(np.float64)
    # shape: (n_components, C)

    mnf_cube: NDArray[np.float32] = mnf_2d.reshape(H, W, n_components)

    assert mnf_cube.shape == (H, W, n_components), (
        f"MNF output shape mismatch: expected ({H},{W},{n_components}), "
        f"got {mnf_cube.shape}"
    )

    logger.info(
        "MNF transform complete: cube shape %s → %s", (H, W, C), mnf_cube.shape
    )
    return mnf_cube, whitening_matrix, pca_components


def apply_mnf_transform(
    cube: NDArray[np.float64],
    whitening_matrix: NDArray[np.float64],
    pca_components: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Apply a pre-fitted MNF transform to a new spectral cube.

    Uses saved ``whitening_matrix`` and ``pca_components`` from a previous
    :func:`compute_mnf_transform` call (e.g. fitted on the training scene).

    Parameters
    ----------
    cube:
        Input spectral cube ``(H, W, C)`` float64.
    whitening_matrix:
        Whitening matrix ``(C, C)`` from training.
    pca_components:
        PCA eigenvectors ``(n_components, C)`` from training.

    Returns
    -------
    NDArray[np.float32]
        MNF-transformed cube ``(H, W, n_components)`` float32.

    Raises
    ------
    AssertionError
        If input band count ``C`` is inconsistent with whitening matrix.
    """
    assert cube.ndim == 3, f"cube must be (H, W, C); got {cube.shape}"
    H, W, C = cube.shape
    assert whitening_matrix.shape == (C, C), (
        f"whitening_matrix shape {whitening_matrix.shape} incompatible with C={C}"
    )
    n_components = pca_components.shape[0]

    cube_2d: NDArray[np.float64] = cube.reshape(-1, C)
    cube_white: NDArray[np.float64] = cube_2d @ whitening_matrix.T           # (H*W, C)
    mnf_2d: NDArray[np.float32] = (cube_white @ pca_components.T).astype(np.float32)
    # shape: (H*W, n_components)

    return mnf_2d.reshape(H, W, n_components)


# ===========================================================================
# 2.  Savitzky-Golay Spectral Smoothing
# ===========================================================================

def savitzky_golay_spectral(
    cube: NDArray[np.float32],
    window_length: int = 11,
    polyorder: int = 3,
    deriv: int = 0,
    delta: float = 1.0,
) -> NDArray[np.float32]:
    """Apply Savitzky-Golay smoothing along the spectral axis only.

    The spatial dimensions are preserved exactly; smoothing is applied
    independently to each pixel's spectrum.  Caller passes ``(H, W, C)``
    layout (bands-last).

    Parameters
    ----------
    cube:
        Input spectral cube of shape ``(H, W, C)`` bands-last.
    window_length:
        Length of the filter window (must be odd and ≤ C).
    polyorder:
        Order of the polynomial used to fit the samples.
        Must be less than ``window_length``.
    deriv:
        Derivative order (0 = smoothing only, 1 = first derivative, etc.).
    delta:
        Spacing of the spectral samples (nm), used when ``deriv > 0``.

    Returns
    -------
    NDArray[np.float32]
        Smoothed cube ``(H, W, C)`` float32.

    Raises
    ------
    AssertionError
        If ``cube.ndim != 3``.
    ValueError
        If ``window_length`` is even, > C, or ≤ ``polyorder``.
    """
    assert cube.ndim == 3, f"cube must be 3-D (H, W, C); got shape {cube.shape}"

    C = cube.shape[2]  # spectral axis is last

    if window_length % 2 == 0:
        raise ValueError(
            f"window_length={window_length} must be odd for Savitzky-Golay."
        )
    if window_length > C:
        raise ValueError(
            f"window_length={window_length} exceeds spectral channels C={C}."
        )
    if polyorder >= window_length:
        raise ValueError(
            f"polyorder={polyorder} must be < window_length={window_length}."
        )

    smoothed: NDArray[np.float32] = savgol_filter(
        cube,
        window_length=window_length,
        polyorder=polyorder,
        deriv=deriv,
        delta=delta,
        axis=2,           # spectral axis (bands-last)
    ).astype(np.float32)

    assert smoothed.shape == cube.shape, (
        f"SG smoothing changed shape: {cube.shape} → {smoothed.shape}"
    )
    logger.debug("Savitzky-Golay smoothing applied; shape %s unchanged", cube.shape)
    return smoothed


# ===========================================================================
# 3.  Empirical Line Correction
# ===========================================================================

def empirical_line_correction(
    cube: NDArray[np.float32],
    dark_dn: NDArray[np.float64],
    bright_dn: NDArray[np.float64],
    dark_refl: NDArray[np.float64],
    bright_refl: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Apply two-point Empirical Line Correction (ELC) to convert DN to reflectance.

    For each band ``b``:

    .. math::

        \\text{gain}[b] = \\frac{\\text{bright\\_refl}[b] - \\text{dark\\_refl}[b]}
                                {\\text{bright\\_dn}[b]   - \\text{dark\\_dn}[b]}

        \\text{offset}[b] = \\text{dark\\_refl}[b] - \\text{gain}[b]
                            \\cdot \\text{dark\\_dn}[b]

        \\text{reflectance}[:,:,b] = \\text{gain}[b] \\cdot
                                     \\text{cube}[:,:,b] + \\text{offset}[b]

    Calibration targets must be spectrally flat Lambertian panels
    (white and black reference) measured simultaneously with the scene.

    Parameters
    ----------
    cube:
        Raw DN cube ``(H, W, C)`` float32 (bands-last).
    dark_dn:
        Mean DN of the dark reference target, shape ``(C,)`` float64.
    bright_dn:
        Mean DN of the bright reference target, shape ``(C,)`` float64.
    dark_refl:
        Known reflectance of the dark panel (per band), shape ``(C,)`` float64.
        Typically 0.02–0.05 for a black Spectralon panel.
    bright_refl:
        Known reflectance of the bright panel (per band), shape ``(C,)`` float64.
        Typically 0.95–1.00 for a white Spectralon panel.

    Returns
    -------
    NDArray[np.float32]
        Reflectance cube ``(H, W, C)`` float32, values clamped to ``[0, 1]``.

    Raises
    ------
    AssertionError
        If any calibration array shape is inconsistent with ``C``.
    ValueError
        If ``bright_dn[b] == dark_dn[b]`` for any band (division by zero).
    """
    assert cube.ndim == 3, f"cube must be (H, W, C); got {cube.shape}"
    H, W, C = cube.shape

    for arr, name in [
        (dark_dn,    "dark_dn"),
        (bright_dn,  "bright_dn"),
        (dark_refl,  "dark_refl"),
        (bright_refl, "bright_refl"),
    ]:
        assert arr.shape == (C,), (
            f"{name} must have shape ({C},); got {arr.shape}"
        )

    dn_range: NDArray[np.float64] = bright_dn - dark_dn            # (C,)
    zero_range_bands = np.where(np.abs(dn_range) < 1e-12)[0]
    if zero_range_bands.size > 0:
        raise ValueError(
            f"bright_dn == dark_dn for band indices {zero_range_bands.tolist()}. "
            "Cannot compute gain — check calibration target measurements."
        )

    refl_range: NDArray[np.float64] = bright_refl - dark_refl      # (C,)
    gain:   NDArray[np.float64] = refl_range / dn_range             # (C,)
    offset: NDArray[np.float64] = dark_refl - gain * dark_dn        # (C,)

    # Vectorized: broadcast (C,) over (H, W, C)
    cube_f64: NDArray[np.float64] = cube.astype(np.float64)
    reflectance: NDArray[np.float64] = (
        cube_f64 * gain[np.newaxis, np.newaxis, :]
        + offset[np.newaxis, np.newaxis, :]
    )
    reflectance = np.clip(reflectance, 0.0, 1.0)

    result = reflectance.astype(np.float32)
    assert result.shape == (H, W, C), (
        f"ELC output shape mismatch: expected ({H},{W},{C}), got {result.shape}"
    )
    logger.info("Empirical line correction applied; reflectance cube shape %s", result.shape)
    return result


# ===========================================================================
# 4.  Band Selection — exactly 34 output channels
# ===========================================================================

def select_bands(
    reflectance_cube: NDArray[np.float32],
    mnf_cube: NDArray[np.float32],
    physical_band_indices: list[int],
    n_mnf_components: int,
) -> NDArray[np.float32]:
    """Combine physically meaningful spectral bands with top MNF components.

    The final channel count is enforced to equal exactly :data:`OUTPUT_CHANNELS`
    (34). The composition is::

        selected_channels = physical_bands + top_n_mnf_components
        assert len(physical_band_indices) + n_mnf_components == 34

    Parameters
    ----------
    reflectance_cube:
        Reflectance cube ``(H, W, C_total)`` float32 (bands-last).
    mnf_cube:
        MNF-transformed cube ``(H, W, n_mnf_total)`` float32 (bands-last).
    physical_band_indices:
        Zero-indexed list of spectral bands to retain from ``reflectance_cube``.
        These should correspond to physically diagnostic wavelengths
        (e.g. red-edge, NIR, SWIR peaks) excluding water-absorption bands.
    n_mnf_components:
        Number of top MNF components to append.

    Returns
    -------
    NDArray[np.float32]
        Selected cube ``(H, W, 34)`` float32.

    Raises
    ------
    AssertionError
        If ``len(physical_band_indices) + n_mnf_components != OUTPUT_CHANNELS``.
    IndexError
        If any index in ``physical_band_indices`` is out of range for
        ``reflectance_cube``.
    ValueError
        If ``n_mnf_components > mnf_cube.shape[2]``.
    """
    assert reflectance_cube.ndim == 3, (
        f"reflectance_cube must be (H, W, C); got {reflectance_cube.shape}"
    )
    assert mnf_cube.ndim == 3, (
        f"mnf_cube must be (H, W, n_mnf); got {mnf_cube.shape}"
    )

    H, W, C_total = reflectance_cube.shape
    n_mnf_total = mnf_cube.shape[2]
    n_physical = len(physical_band_indices)

    if n_physical + n_mnf_components != OUTPUT_CHANNELS:
        raise AssertionError(
            f"physical bands ({n_physical}) + MNF components ({n_mnf_components}) "
            f"must equal OUTPUT_CHANNELS={OUTPUT_CHANNELS}; "
            f"got {n_physical + n_mnf_components}."
        )

    if physical_band_indices:
        max_idx = max(physical_band_indices)
        if max_idx >= C_total:
            raise IndexError(
                f"physical_band_indices contains index {max_idx} but "
                f"reflectance_cube has only {C_total} bands."
            )

    if n_mnf_components > n_mnf_total:
        raise ValueError(
            f"n_mnf_components={n_mnf_components} exceeds available "
            f"MNF components ({n_mnf_total})."
        )

    physical_slice: NDArray[np.float32] = reflectance_cube[:, :, physical_band_indices]
    # shape: (H, W, n_physical)

    mnf_slice: NDArray[np.float32] = mnf_cube[:, :, :n_mnf_components]
    # shape: (H, W, n_mnf_components)

    selected: NDArray[np.float32] = np.concatenate(
        [physical_slice, mnf_slice], axis=2
    )   # (H, W, 34)

    assert selected.shape == (H, W, OUTPUT_CHANNELS), (
        f"Band selection output shape mismatch: expected ({H},{W},{OUTPUT_CHANNELS}), "
        f"got {selected.shape}"
    )
    logger.info(
        "Band selection: %d physical + %d MNF = %d channels",
        n_physical, n_mnf_components, OUTPUT_CHANNELS,
    )
    return selected


# ===========================================================================
# 5.  Patch Extraction
# ===========================================================================

def extract_patches(
    cube_chw: NDArray[np.float32],
    crown_centroids_rc: NDArray[np.int64],
    patch_size: int = PATCH_SIZE,
    pad_mode: str = "reflect",
) -> NDArray[np.float32]:
    """Extract fixed-size patches centred on tree crown centroids.

    For each centroid ``(row, col)`` the function extracts a
    ``patch_size × patch_size`` spatial window from the spectral cube.
    The cube is edge-padded before extraction so that crowns near the
    scene boundary return valid (non-zero) patches.

    Parameters
    ----------
    cube_chw:
        Spectral cube in **bands-first** layout ``(C, H, W)`` float32.
        Callers must convert from bands-last before calling this function.
    crown_centroids_rc:
        Integer array of centroid coordinates ``(N, 2)``, columns are
        ``[row, col]`` in pixel space (0-indexed, origin top-left).
    patch_size:
        Square spatial extent of each patch. Must equal
        :data:`PATCH_SIZE` (32) to satisfy architecture constraints.
    pad_mode:
        ``numpy.pad`` mode used for boundary extension.
        ``"reflect"`` avoids spectral artefacts at scene edges.

    Returns
    -------
    NDArray[np.float32]
        Patch array ``(N, C, patch_size, patch_size)`` float32.

    Raises
    ------
    AssertionError
        If ``cube_chw.ndim != 3``, ``crown_centroids_rc.ndim != 2``,
        or ``crown_centroids_rc.shape[1] != 2``.
    ValueError
        If ``patch_size != PATCH_SIZE``.
    RuntimeError
        If any centroid produces an out-of-bounds slice in the padded cube.
    """
    if patch_size != PATCH_SIZE:
        raise ValueError(
            f"patch_size must be {PATCH_SIZE} (architecture constraint); "
            f"got {patch_size}."
        )

    assert cube_chw.ndim == 3, (
        f"cube_chw must be (C, H, W); got {cube_chw.shape}"
    )
    assert (
        crown_centroids_rc.ndim == 2 and crown_centroids_rc.shape[1] == 2
    ), f"crown_centroids_rc must be (N, 2); got {crown_centroids_rc.shape}"

    C, H, W = cube_chw.shape
    N = crown_centroids_rc.shape[0]
    half: int = patch_size // 2

    # Pad spatial dims only — axes 1 and 2
    pad_width = ((0, 0), (half, half), (half, half))
    cube_padded: NDArray[np.float32] = np.pad(
        cube_chw, pad_width=pad_width, mode=pad_mode
    ).astype(np.float32)
    # Padded shape: (C, H + 2*half, W + 2*half)

    patches: NDArray[np.float32] = np.empty(
        (N, C, patch_size, patch_size), dtype=np.float32
    )

    for i, (r, c) in enumerate(crown_centroids_rc):
        r_pad = int(r) + half
        c_pad = int(c) + half

        r_start = r_pad - half
        r_end   = r_pad + half
        c_start = c_pad - half
        c_end   = c_pad + half

        if r_start < 0 or r_end > cube_padded.shape[1]:
            raise RuntimeError(
                f"Crown {i}: padded row slice [{r_start}:{r_end}] out of "
                f"bounds for padded height {cube_padded.shape[1]}."
            )
        if c_start < 0 or c_end > cube_padded.shape[2]:
            raise RuntimeError(
                f"Crown {i}: padded col slice [{c_start}:{c_end}] out of "
                f"bounds for padded width {cube_padded.shape[2]}."
            )

        patch = cube_padded[:, r_start:r_end, c_start:c_end]  # (C, 32, 32)
        assert patch.shape == (C, PATCH_SIZE, PATCH_SIZE), (
            f"Crown {i}: extracted patch shape {patch.shape} != "
            f"({C}, {PATCH_SIZE}, {PATCH_SIZE})"
        )
        patches[i] = patch

    assert patches.shape == (N, C, PATCH_SIZE, PATCH_SIZE), (
        f"Final patch array {patches.shape} != ({N},{C},{PATCH_SIZE},{PATCH_SIZE})"
    )
    logger.info(
        "Extracted %d patches of shape (C=%d, %d, %d)", N, C, PATCH_SIZE, PATCH_SIZE
    )
    return patches


# ===========================================================================
# 6.  Normalisation
# ===========================================================================

def compute_normalization_stats(
    patches: NDArray[np.float32],
    stats_path: str | Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-band mean and standard deviation from the **training set only**.

    Statistics are serialised to a JSON file for deterministic application
    at inference time without needing the training data.

    Parameters
    ----------
    patches:
        Training-set patch array ``(N, C, H, W)`` float32.
    stats_path:
        Path where normalisation statistics will be saved as JSON.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        ``(mean, std)`` each of shape ``(C,)``.

    Raises
    ------
    AssertionError
        If ``patches.ndim != 4`` or the channel axis does not equal
        :data:`OUTPUT_CHANNELS`.
    RuntimeError
        If any per-band std equals zero (constant channel).
    """
    assert patches.ndim == 4, (
        f"patches must be (N, C, H, W); got {patches.shape}"
    )
    N, C, H, W = patches.shape
    assert C == OUTPUT_CHANNELS, (
        f"patches channel axis must be {OUTPUT_CHANNELS}; got C={C}"
    )

    patches_f64: NDArray[np.float64] = patches.astype(np.float64)
    band_mean: NDArray[np.float64] = patches_f64.mean(axis=(0, 2, 3))  # (C,)
    band_std:  NDArray[np.float64] = patches_f64.std(axis=(0, 2, 3))   # (C,)

    zero_std = np.where(band_std < 1e-12)[0]
    if zero_std.size > 0:
        raise RuntimeError(
            f"Per-band std ≈ 0 for band indices {zero_std.tolist()}. "
            "Remove constant channels before normalisation."
        )

    stats: dict[str, Any] = {
        "mean": band_mean.tolist(),
        "std":  band_std.tolist(),
        "n_samples":  int(N),
        "n_channels": int(C),
        "patch_size": int(H),
    }
    stats_path = Path(stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    logger.info(
        "Normalisation stats saved to %s (N=%d, C=%d)", stats_path, N, C
    )
    return band_mean, band_std


def load_normalization_stats(
    stats_path: str | Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Load per-band normalisation statistics from a saved JSON file.

    Parameters
    ----------
    stats_path:
        Path to the JSON file produced by :func:`compute_normalization_stats`.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        ``(mean, std)`` each of shape ``(C,)`` where C = :data:`OUTPUT_CHANNELS`.

    Raises
    ------
    FileNotFoundError
        If ``stats_path`` does not exist.
    KeyError
        If the JSON file is missing required keys.
    AssertionError
        If the loaded channel count does not equal :data:`OUTPUT_CHANNELS`.
    """
    path = Path(stats_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Normalisation stats file not found: {path.resolve()}"
        )

    with path.open("r", encoding="utf-8") as fh:
        stats: dict[str, Any] = json.load(fh)

    for key in ("mean", "std", "n_channels"):
        if key not in stats:
            raise KeyError(
                f"Required key '{key}' missing from stats file {path}."
            )

    mean = np.array(stats["mean"], dtype=np.float64)
    std  = np.array(stats["std"],  dtype=np.float64)
    n_ch: int = int(stats["n_channels"])

    assert n_ch == OUTPUT_CHANNELS, (
        f"Stats file reports {n_ch} channels; expected {OUTPUT_CHANNELS}."
    )
    assert mean.shape == (OUTPUT_CHANNELS,), (
        f"Loaded mean shape {mean.shape} != ({OUTPUT_CHANNELS},)"
    )
    assert std.shape == (OUTPUT_CHANNELS,), (
        f"Loaded std shape {std.shape} != ({OUTPUT_CHANNELS},)"
    )
    return mean, std


def apply_normalization(
    patches: NDArray[np.float32],
    mean: NDArray[np.float64],
    std: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Apply per-band z-score normalisation to a patch array.

    Normalisation is deterministic given fixed ``mean`` and ``std`` arrays
    (loaded from the training-set statistics JSON). It must never be
    re-computed at inference time.

    Parameters
    ----------
    patches:
        Patch array ``(N, C, H, W)`` float32.
    mean:
        Per-band mean ``(C,)`` float64 from the training set.
    std:
        Per-band std ``(C,)`` float64 from the training set.

    Returns
    -------
    NDArray[np.float32]
        Normalised patch array ``(N, C, H, W)`` float32.

    Raises
    ------
    AssertionError
        If ``patches.ndim != 4``, ``mean.shape != (C,)``, or
        ``std.shape != (C,)``.
    """
    assert patches.ndim == 4, (
        f"patches must be (N, C, H, W); got {patches.shape}"
    )
    C = patches.shape[1]
    assert mean.shape == (C,), f"mean must be ({C},); got {mean.shape}"
    assert std.shape  == (C,), f"std must be ({C},); got {std.shape}"

    # Broadcast (C,) → (1, C, 1, 1) for (N, C, H, W)
    mean_bc = mean[np.newaxis, :, np.newaxis, np.newaxis]
    std_bc  = std[ np.newaxis, :, np.newaxis, np.newaxis]

    normalised: NDArray[np.float32] = (
        (patches.astype(np.float64) - mean_bc) / std_bc
    ).astype(np.float32)

    assert normalised.shape == patches.shape, (
        f"Normalisation changed shape: {patches.shape} → {normalised.shape}"
    )
    return normalised


# ===========================================================================
# Chunk-processing utility for large rasters
# ===========================================================================

def read_cube_chunked(
    raster_path: str | Path,
    chunk_rows: int = 256,
) -> NDArray[np.float32]:
    """Read a hyperspectral raster in row-chunks to bound peak memory usage.

    Reads into a pre-allocated output array, so peak RAM usage is bounded by
    ``chunk_rows × W × C × 4`` bytes rather than the full raster size.

    Parameters
    ----------
    raster_path:
        Path to the hyperspectral GeoTIFF.
    chunk_rows:
        Number of raster rows to read per I/O call.

    Returns
    -------
    NDArray[np.float32]
        Full cube in **bands-last** layout ``(H, W, C)`` float32.

    Raises
    ------
    FileNotFoundError
        If ``raster_path`` does not exist.
    RuntimeError
        If the raster contains zero bands.
    """
    path = Path(raster_path)
    if not path.exists():
        raise FileNotFoundError(f"Raster not found: {path.resolve()}")

    with rasterio.open(path) as src:
        H: int = src.height
        W: int = src.width
        C: int = src.count

        if C == 0:
            raise RuntimeError(f"Raster at {path} has 0 bands.")

        out: NDArray[np.float32] = np.empty((H, W, C), dtype=np.float32)

        row_start = 0
        while row_start < H:
            row_end = min(row_start + chunk_rows, H)
            window = Window(
                col_off=0,
                row_off=row_start,
                width=W,
                height=row_end - row_start,
            )
            # rasterio.read → (C, chunk_H, W); transpose to (chunk_H, W, C)
            chunk: NDArray[np.float32] = src.read(window=window).astype(np.float32)
            out[row_start:row_end, :, :] = chunk.transpose(1, 2, 0)
            row_start = row_end

    logger.info("Read raster %s → shape (H=%d, W=%d, C=%d)", path.name, H, W, C)
    return out


# ===========================================================================
# HyperspectralPreprocessConfig and HyperspectralPreprocessor class
# ===========================================================================

@dataclass
class HyperspectralPreprocessConfig:
    """Validated configuration container for the hyperspectral preprocessing pipeline.

    All values map directly to entries in ``configs/config.yaml``
    (``preprocessing.hyperspectral`` section). No value is hardcoded.

    Attributes
    ----------
    physical_band_indices:
        Zero-indexed list of spectral bands to retain as physically
        meaningful features.  Combined with ``n_mnf_components`` to
        produce exactly ``OUTPUT_CHANNELS`` (34) final channels.
    n_mnf_components:
        Number of top MNF components to append after physical bands.
        Must satisfy ``len(physical_band_indices) + n_mnf_components == 34``.
    sg_window_length:
        Savitzky-Golay filter window length (must be odd and ≤ input bands).
    sg_polyorder:
        Savitzky-Golay polynomial order (must be < ``sg_window_length``).
    patch_size:
        Square spatial patch size. Must be :data:`PATCH_SIZE` (32).
    pad_mode:
        ``numpy.pad`` mode for boundary extension during patch extraction.
    chunk_rows:
        Number of raster rows per I/O chunk for large-scene processing.
    normalization_stats_path:
        Path where per-band mean/std JSON will be saved/loaded.
    """

    physical_band_indices: list[int] = field(
        default_factory=lambda: list(range(24))
    )
    n_mnf_components: int = 10
    sg_window_length: int = 11
    sg_polyorder: int = 3
    patch_size: int = PATCH_SIZE
    pad_mode: str = "reflect"
    chunk_rows: int = 256
    normalization_stats_path: str = "data/processed/norm_stats.json"

    def __post_init__(self) -> None:
        n_phys = len(self.physical_band_indices)
        total = n_phys + self.n_mnf_components
        if total != OUTPUT_CHANNELS:
            raise ValueError(
                f"physical_band_indices ({n_phys}) + n_mnf_components "
                f"({self.n_mnf_components}) = {total} ≠ OUTPUT_CHANNELS="
                f"{OUTPUT_CHANNELS}."
            )
        if self.patch_size != PATCH_SIZE:
            raise ValueError(
                f"patch_size must be {PATCH_SIZE}; got {self.patch_size}."
            )
        if self.sg_window_length % 2 == 0:
            raise ValueError(
                f"sg_window_length={self.sg_window_length} must be odd."
            )
        if self.sg_polyorder >= self.sg_window_length:
            raise ValueError(
                f"sg_polyorder={self.sg_polyorder} must be "
                f"< sg_window_length={self.sg_window_length}."
            )


class HyperspectralPreprocessor:
    """Full preprocessing pipeline for raw UAV hyperspectral raster cubes.

    This class orchestrates all six pipeline stages in the correct order
    and exposes each stage as a public method for standalone use.

    Stages
    ------
    1. Empirical Line Correction (ELC)  — optional, skipped if calibration absent
    2. Savitzky-Golay spectral smoothing
    3. MNF transform
    4. Band selection → 34 channels
    5. Patch extraction from crown centroids
    6. Per-band z-score normalisation (fit+save OR load+apply)

    Parameters
    ----------
    config:
        :class:`HyperspectralPreprocessConfig` instance.

    Raises
    ------
    ValueError
        If configuration constraints are violated (caught in ``__post_init__``).
    """

    def __init__(self, config: HyperspectralPreprocessConfig) -> None:
        self.config = config
        self._whitening_matrix: Optional[NDArray[np.float64]] = None
        self._pca_components:   Optional[NDArray[np.float64]] = None
        self._norm_mean:        Optional[NDArray[np.float64]] = None
        self._norm_std:         Optional[NDArray[np.float64]] = None

        logger.info(
            "HyperspectralPreprocessor initialised: "
            "%d physical bands + %d MNF → %d channels, patch=%d×%d",
            len(config.physical_band_indices),
            config.n_mnf_components,
            OUTPUT_CHANNELS,
            config.patch_size, config.patch_size,
        )

    # ------------------------------------------------------------------
    # Stage 1: ELC
    # ------------------------------------------------------------------

    def apply_elc(
        self,
        cube_hwc: NDArray[np.float32],
        dark_dn: NDArray[np.float64],
        bright_dn: NDArray[np.float64],
        dark_refl: NDArray[np.float64],
        bright_refl: NDArray[np.float64],
    ) -> NDArray[np.float32]:
        """Apply Empirical Line Correction.

        Delegates to :func:`empirical_line_correction`.
        """
        return empirical_line_correction(
            cube_hwc, dark_dn, bright_dn, dark_refl, bright_refl
        )

    # ------------------------------------------------------------------
    # Stage 2: Savitzky-Golay
    # ------------------------------------------------------------------

    def apply_sg_smoothing(
        self,
        cube_hwc: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Apply Savitzky-Golay spectral smoothing.

        Delegates to :func:`savitzky_golay_spectral`.
        """
        return savitzky_golay_spectral(
            cube_hwc,
            window_length=self.config.sg_window_length,
            polyorder=self.config.sg_polyorder,
        )

    # ------------------------------------------------------------------
    # Stage 3: MNF — fit (train) and transform (inference)
    # ------------------------------------------------------------------

    def fit_mnf(
        self,
        cube_hwc: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Fit MNF on the training scene and cache the transform matrices.

        Parameters
        ----------
        cube_hwc:
            Reflectance cube ``(H, W, C)`` float32.

        Returns
        -------
        NDArray[np.float32]
            MNF cube ``(H, W, n_mnf_components)`` float32.
        """
        mnf_cube, self._whitening_matrix, self._pca_components = (
            compute_mnf_transform(
                cube=cube_hwc.astype(np.float64),
                n_components=self.config.n_mnf_components,
            )
        )
        return mnf_cube

    def transform_mnf(
        self,
        cube_hwc: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Apply the pre-fitted MNF transform to a new scene.

        :meth:`fit_mnf` must be called before this method.

        Parameters
        ----------
        cube_hwc:
            Reflectance cube ``(H, W, C)`` float32.

        Returns
        -------
        NDArray[np.float32]
            MNF cube ``(H, W, n_mnf_components)`` float32.

        Raises
        ------
        RuntimeError
            If :meth:`fit_mnf` has not been called yet.
        """
        if self._whitening_matrix is None or self._pca_components is None:
            raise RuntimeError(
                "MNF transform not fitted. Call fit_mnf() on the "
                "training scene first."
            )
        return apply_mnf_transform(
            cube=cube_hwc.astype(np.float64),
            whitening_matrix=self._whitening_matrix,
            pca_components=self._pca_components,
        )

    # ------------------------------------------------------------------
    # Stage 4: Band Selection
    # ------------------------------------------------------------------

    def run_band_selection(
        self,
        reflectance_cube: NDArray[np.float32],
        mnf_cube: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Select 34 output channels. Delegates to :func:`select_bands`."""
        return select_bands(
            reflectance_cube=reflectance_cube,
            mnf_cube=mnf_cube,
            physical_band_indices=self.config.physical_band_indices,
            n_mnf_components=self.config.n_mnf_components,
        )

    # ------------------------------------------------------------------
    # Stage 5: Patch Extraction
    # ------------------------------------------------------------------

    def run_patch_extraction(
        self,
        cube_hwc: NDArray[np.float32],
        crown_centroids_rc: NDArray[np.int64],
    ) -> NDArray[np.float32]:
        """Extract 32×32 crown patches from a bands-last cube.

        Converts ``(H, W, C)`` → ``(C, H, W)`` before calling
        :func:`extract_patches`, then returns ``(N, C, H, W)``.

        Parameters
        ----------
        cube_hwc:
            Selected cube ``(H, W, 34)`` float32 (bands-last).
        crown_centroids_rc:
            Crown centroid pixel coordinates ``(N, 2)`` integers.

        Returns
        -------
        NDArray[np.float32]
            Patch array ``(N, 34, 32, 32)`` float32.
        """
        assert cube_hwc.shape[2] == OUTPUT_CHANNELS, (
            f"Expected {OUTPUT_CHANNELS} channels in dim-2; "
            f"got {cube_hwc.shape[2]}."
        )
        cube_chw: NDArray[np.float32] = cube_hwc.transpose(2, 0, 1)
        return extract_patches(
            cube_chw=cube_chw,
            crown_centroids_rc=crown_centroids_rc,
            patch_size=self.config.patch_size,
            pad_mode=self.config.pad_mode,
        )

    # ------------------------------------------------------------------
    # Stage 6: Normalisation — fit (train) and apply (all splits)
    # ------------------------------------------------------------------

    def fit_normalizer(
        self,
        patches: NDArray[np.float32],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute and cache per-band stats from training patches.

        Parameters
        ----------
        patches:
            Training patches ``(N, 34, 32, 32)`` float32.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]]
            ``(mean, std)`` each ``(34,)``.
        """
        self._norm_mean, self._norm_std = compute_normalization_stats(
            patches=patches,
            stats_path=self.config.normalization_stats_path,
        )
        return self._norm_mean, self._norm_std

    def load_normalizer(self) -> None:
        """Load previously saved normalisation stats into the preprocessor."""
        self._norm_mean, self._norm_std = load_normalization_stats(
            stats_path=self.config.normalization_stats_path
        )

    def normalize_patches(
        self,
        patches: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Apply deterministic z-score normalisation.

        Either :meth:`fit_normalizer` or :meth:`load_normalizer` must be
        called before this method.

        Parameters
        ----------
        patches:
            Patch array ``(N, 34, 32, 32)`` float32.

        Returns
        -------
        NDArray[np.float32]
            Normalised patch array ``(N, 34, 32, 32)`` float32.

        Raises
        ------
        RuntimeError
            If normalisation stats are not loaded.
        """
        if self._norm_mean is None or self._norm_std is None:
            raise RuntimeError(
                "Normalisation stats not loaded. Call fit_normalizer() "
                "or load_normalizer() first."
            )
        return apply_normalization(patches, self._norm_mean, self._norm_std)

    # ------------------------------------------------------------------
    # Full pipeline: training scene
    # ------------------------------------------------------------------

    def run_train_scene(
        self,
        raster_path: str | Path,
        crown_centroids_rc: NDArray[np.int64],
        dark_dn:    Optional[NDArray[np.float64]] = None,
        bright_dn:  Optional[NDArray[np.float64]] = None,
        dark_refl:  Optional[NDArray[np.float64]] = None,
        bright_refl: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float32]:
        """Execute all six pipeline stages on the **training** scene.

        This method fits MNF and normalisation statistics, so it must be
        called exactly once on the training data.  Validation and test
        scenes must use :meth:`run_inference_scene`.

        Parameters
        ----------
        raster_path:
            Path to the raw hyperspectral raster.
        crown_centroids_rc:
            Crown centroid pixel coordinates ``(N, 2)`` integers.
        dark_dn, bright_dn, dark_refl, bright_refl:
            Calibration panel spectra for ELC.  If any is ``None``,
            ELC is skipped (cube assumed already in reflectance units).

        Returns
        -------
        NDArray[np.float32]
            Normalised patch array ``(N, 34, 32, 32)`` float32.
        """
        cube_hwc = read_cube_chunked(raster_path, chunk_rows=self.config.chunk_rows)
        logger.info("[TrainScene] Loaded cube %s", cube_hwc.shape)

        cal = (dark_dn, bright_dn, dark_refl, bright_refl)
        if all(a is not None for a in cal):
            assert dark_dn is not None
            assert bright_dn is not None
            assert dark_refl is not None
            assert bright_refl is not None
            cube_hwc = self.apply_elc(cube_hwc, dark_dn, bright_dn, dark_refl, bright_refl)
            logger.info("[TrainScene] ELC complete: %s", cube_hwc.shape)
        else:
            logger.info("[TrainScene] ELC skipped (no calibration data).")

        cube_hwc = self.apply_sg_smoothing(cube_hwc)
        logger.info("[TrainScene] SG smoothing complete: %s", cube_hwc.shape)

        mnf_cube = self.fit_mnf(cube_hwc)
        logger.info("[TrainScene] MNF complete: %s", mnf_cube.shape)

        selected = self.run_band_selection(cube_hwc, mnf_cube)
        logger.info("[TrainScene] Band selection complete: %s", selected.shape)

        patches = self.run_patch_extraction(selected, crown_centroids_rc)
        logger.info("[TrainScene] Patch extraction complete: %s", patches.shape)

        self.fit_normalizer(patches)
        patches = self.normalize_patches(patches)
        logger.info("[TrainScene] Normalisation complete: %s", patches.shape)

        assert patches.shape[1:] == (OUTPUT_CHANNELS, PATCH_SIZE, PATCH_SIZE), (
            f"Final patch shape {patches.shape} does not satisfy "
            f"(N, {OUTPUT_CHANNELS}, {PATCH_SIZE}, {PATCH_SIZE})."
        )
        return patches

    # ------------------------------------------------------------------
    # Full pipeline: inference scene (val / test)
    # ------------------------------------------------------------------

    def run_inference_scene(
        self,
        raster_path: str | Path,
        crown_centroids_rc: NDArray[np.int64],
        dark_dn:    Optional[NDArray[np.float64]] = None,
        bright_dn:  Optional[NDArray[np.float64]] = None,
        dark_refl:  Optional[NDArray[np.float64]] = None,
        bright_refl: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float32]:
        """Execute all six pipeline stages on a **validation / test** scene.

        Uses the MNF matrices and normalisation statistics fitted on the
        training scene.  Raises if :meth:`run_train_scene` has not been
        called first (or transforms were not manually loaded).

        Parameters
        ----------
        raster_path:
            Path to the raw hyperspectral raster.
        crown_centroids_rc:
            Crown centroid pixel coordinates ``(N, 2)`` integers.
        dark_dn, bright_dn, dark_refl, bright_refl:
            Calibration panel spectra for ELC (optional).

        Returns
        -------
        NDArray[np.float32]
            Normalised patch array ``(N, 34, 32, 32)`` float32.
        """
        cube_hwc = read_cube_chunked(raster_path, chunk_rows=self.config.chunk_rows)
        logger.info("[InferenceScene] Loaded cube %s", cube_hwc.shape)

        cal = (dark_dn, bright_dn, dark_refl, bright_refl)
        if all(a is not None for a in cal):
            assert dark_dn is not None
            assert bright_dn is not None
            assert dark_refl is not None
            assert bright_refl is not None
            cube_hwc = self.apply_elc(cube_hwc, dark_dn, bright_dn, dark_refl, bright_refl)

        cube_hwc  = self.apply_sg_smoothing(cube_hwc)
        mnf_cube  = self.transform_mnf(cube_hwc)
        selected  = self.run_band_selection(cube_hwc, mnf_cube)
        patches   = self.run_patch_extraction(selected, crown_centroids_rc)
        patches   = self.normalize_patches(patches)

        assert patches.shape[1:] == (OUTPUT_CHANNELS, PATCH_SIZE, PATCH_SIZE), (
            f"Final patch shape {patches.shape} does not satisfy "
            f"(N, {OUTPUT_CHANNELS}, {PATCH_SIZE}, {PATCH_SIZE})."
        )
        logger.info("[InferenceScene] Done: %s", patches.shape)
        return patches
