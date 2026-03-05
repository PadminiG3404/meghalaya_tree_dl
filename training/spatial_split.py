"""
spatial_split.py
================
Spatially-independent train / validation / test dataset splitting.

Constraint: No random tree-level splitting. All partitions must be
spatially disjoint at the grid-cell level to prevent spatial autocorrelation
leakage between training and evaluation sets.

Primary approach (used by :meth:`SpatialSplitter.split`)
--------------------------------------------------------
1. Assign each tree to a grid cell ID based on (x, y) and ``grid_size_m``.
2. Deterministically shuffle grid cells using ``seed``.
3. Assign cells to train / val / test following the configured ratios
   (default 60 / 20 / 20).
4. Enforce a spatial buffer: no test-cell centroid may be within
   ``buffer_m`` metres of any train-cell centroid.  Violating cells are
   reassigned to val.
5. Optionally stratify cell assignment by majority species label.

Additional strategies
---------------------
"block"          — block-based grid partition (ratios honoured)
"checkerboard"   — checkerboard assignment across grid cells
"kmeans_spatial" — spatial K-Means cluster assignment

Reference
---------
Valavi, R. et al. (2019). blockCV: An r package for generating spatially or
environmentally separated folds. *Methods in Ecology and Evolution*, 10(2).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SpatialSplitConfig:
    """Validated configuration for spatial data splitting.

    Attributes
    ----------
    grid_size_m:
        Width / height of each spatial grid cell in metres (default 25 m).
    train_ratio:
        Target fraction of samples for training (default 0.60).
    val_ratio:
        Target fraction of samples for validation (default 0.20).
    test_ratio:
        Target fraction for test (default 0.20).
        Constraint: train + val + test must equal 1.0 ± 1e-6.
    buffer_m:
        Minimum distance in metres that must separate any test-cell centroid
        from any train-cell centroid (default 500 m).
    seed:
        Random seed for deterministic cell shuffling.
    stratify:
        If True, attempt stratified cell assignment balanced by majority
        species label among the trees in each cell.
    method:
        Spatial partitioning strategy when calling :meth:`SpatialSplitter.split`.
        ``"grid"`` uses the primary grid+buffer approach.
        ``"block"`` | ``"checkerboard"`` | ``"kmeans_spatial"`` use the
        corresponding alternative strategies.
    max_buffer_reassign_iters:
        Maximum iterations allowed when resolving buffer violations.
        Raise ``RuntimeError`` if not satisfied within this budget.
    """

    grid_size_m: float = 25.0
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20
    buffer_m: float = 500.0
    seed: int = 42
    stratify: bool = True
    method: Literal[
        "grid", "block", "checkerboard", "kmeans_spatial"
    ] = "grid"
    max_buffer_reassign_iters: int = 200

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, "
                f"got {total:.8f}."
            )
        if self.grid_size_m <= 0:
            raise ValueError(
                f"grid_size_m must be > 0, got {self.grid_size_m}."
            )
        if self.buffer_m < 0:
            raise ValueError(
                f"buffer_m must be ≥ 0, got {self.buffer_m}."
            )
        valid_methods = {"grid", "block", "checkerboard", "kmeans_spatial"}
        if self.method not in valid_methods:
            raise ValueError(
                f"method must be one of {sorted(valid_methods)}, "
                f"got '{self.method}'."
            )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _cell_id(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    grid_size: float,
) -> NDArray[np.int64]:
    """Map (x, y) coordinates to integer (row, col) grid cell indices.

    Cell IDs are encoded as ``row * large_prime + col`` to produce a unique
    1-D integer per cell.

    Returns
    -------
    NDArray[np.int64]
        Per-sample cell ID, shape (N,).
    """
    col = np.floor(x / grid_size).astype(np.int64)
    row = np.floor(y / grid_size).astype(np.int64)

    # Shift to non-negative by offsetting by minimum
    col -= col.min()
    row -= row.min()

    # Pack into unique int: row * n_cols + col
    n_cols = int(col.max()) + 1
    return row * n_cols + col


def _cell_centroids(
    df: pd.DataFrame,
    cell_col: str = "__cell_id",
) -> pd.DataFrame:
    """Compute the mean (x, y) centroid of each cell.

    Returns DataFrame with columns: cell_id, cx, cy, count, majority_species.
    """
    agg: dict[str, object] = {
        "x": "mean",
        "y": "mean",
        "tree_id": "count",
    }
    if "species_label" in df.columns:
        agg["species_label"] = lambda s: s.mode().iloc[0] if len(s) else -1

    grouped = df.groupby(cell_col).agg(agg).reset_index()
    grouped.columns = [
        "cell_id", "cx", "cy", "count"
    ] + (["majority_species"] if "species_label" in df.columns else [])
    return grouped


def _pairwise_min_dist(
    a_xy: NDArray[np.float64],
    b_xy: NDArray[np.float64],
) -> float:
    """Return the minimum Euclidean distance between any pair (a, b).

    Uses vectorised broadcasting — suitable for moderate set sizes.
    """
    if len(a_xy) == 0 or len(b_xy) == 0:
        return np.inf
    # (|A|, 1, 2) - (1, |B|, 2) → (|A|, |B|)
    diff = a_xy[:, None, :] - b_xy[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return float(dist.min())


def _check_leakage(
    train_centroids: NDArray[np.float64],
    test_centroids: NDArray[np.float64],
    buffer_m: float,
) -> list[int]:
    """Return indices (into test_centroids) that violate the buffer.

    A test cell violates if its minimum distance to **any** train cell
    is < buffer_m.
    """
    if len(train_centroids) == 0 or len(test_centroids) == 0 or buffer_m == 0:
        return []
    # (N_test, N_train) distance matrix
    diff = test_centroids[:, None, :] - train_centroids[None, :, :]   # (T, R, 2)
    dist = np.sqrt((diff ** 2).sum(axis=2))                            # (T, R)
    min_to_train = dist.min(axis=1)                                    # (T,)
    return list(np.where(min_to_train < buffer_m)[0])


def _assign_ratios(
    n_cells: int,
    train_ratio: float,
    val_ratio: float,
) -> NDArray[np.int8]:
    """Return per-cell split labels (0=train, 1=val, 2=test) by ratio.

    Parameters
    ----------
    n_cells:
        Total number of cells.
    train_ratio, val_ratio:
        Proportions; test proportion is implied.

    Returns
    -------
    NDArray[np.int8]
        Array of shape (n_cells,) with values in {0, 1, 2}.
    """
    labels = np.empty(n_cells, dtype=np.int8)
    n_train = round(n_cells * train_ratio)
    n_val   = round(n_cells * val_ratio)
    n_test  = n_cells - n_train - n_val
    if n_test < 0:
        n_val += n_test
        n_test = 0
    labels[:n_train]             = 0   # train
    labels[n_train:n_train + n_val] = 1   # val
    labels[n_train + n_val:]     = 2   # test
    return labels


# ---------------------------------------------------------------------------
# Main splitter
# ---------------------------------------------------------------------------

class SpatialSplitter:
    """Spatially-independent partitioner for geospatial tree sample datasets.

    Parameters
    ----------
    config:
        Validated :class:`SpatialSplitConfig` instance.

    Raises
    ------
    ValueError
        If ratio constraints are violated (see :class:`SpatialSplitConfig`).
    """

    SUPPORTED_METHODS: frozenset[str] = frozenset(
        {"grid", "block", "checkerboard", "kmeans_spatial"}
    )

    def __init__(self, config: SpatialSplitConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)

    # ------------------------------------------------------------------
    # Primary public interface
    # ------------------------------------------------------------------

    def split(
        self,
        df: pd.DataFrame,
    ) -> dict[str, NDArray[np.int64]]:
        """Assign each tree to a train / val / test partition.

        Dispatches to the configured :attr:`SpatialSplitConfig.method`.
        For ``"grid"`` (default), applies the full grid+buffer pipeline.

        Parameters
        ----------
        df:
            DataFrame with columns ``tree_id``, ``x``, ``y``
            (and optionally ``species_label``).

        Returns
        -------
        dict[str, NDArray[np.int64]]
            Keys ``"train"``, ``"val"``, ``"test"``.
            Values: integer indices into ``df`` (zero-based row positions).

        Raises
        ------
        ValueError
            If required columns are missing, or any partition is empty.
        RuntimeError
            If the spatial buffer cannot be satisfied within
            ``config.max_buffer_reassign_iters``.
        """
        required = {"tree_id", "x", "y"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"DataFrame is missing required columns: {sorted(missing)}. "
                f"Available: {list(df.columns)}"
            )

        method = self.config.method
        if method == "grid":
            indices = self._grid_buffer_split(df)
        elif method == "block":
            indices = self._block_split(df[["x", "y"]].to_numpy(np.float64))
        elif method == "checkerboard":
            indices = self._checkerboard_split(df[["x", "y"]].to_numpy(np.float64))
        elif method == "kmeans_spatial":
            indices = self._kmeans_spatial_split(df[["x", "y"]].to_numpy(np.float64))
        else:
            raise ValueError(f"Unknown method '{method}'.")  # pragma: no cover

        # Final sanity check — no partition may be empty
        for split_name in _SPLITS:
            if len(indices[split_name]) == 0:
                raise ValueError(
                    f"Partition '{split_name}' is empty after splitting. "
                    "Reduce grid_size_m or adjust split ratios."
                )

        self._log_split_summary(df, indices)
        return indices

    # ------------------------------------------------------------------
    # Grid + buffer split (primary method)
    # ------------------------------------------------------------------

    def _grid_buffer_split(
        self,
        df: pd.DataFrame,
    ) -> dict[str, NDArray[np.int64]]:
        """Full grid-cell split with spatial buffer enforcement.

        Steps
        -----
        1. Assign each tree to a grid cell.
        2. Compute per-cell centroids and majority species.
        3. Deterministically shuffle cells using the seeded RNG.
        4. Assign cells 60 / 20 / 20 by count.
        5. Enforce buffer_m: any test cell within buffer_m of a train cell
           is moved to val.  Repeat until no violations remain or until
           ``max_buffer_reassign_iters`` is exhausted.
        6. Map cell assignments back to per-tree row indices.
        """
        cfg = self.config
        x = df["x"].to_numpy(np.float64)
        y = df["y"].to_numpy(np.float64)

        # Step 1: assign trees to cells
        cell_ids = _cell_id(x, y, cfg.grid_size_m)
        df = df.copy()
        df["__cell_id"] = cell_ids

        # Step 2: cell metadata
        cell_df = _cell_centroids(df, "__cell_id")
        n_cells = len(cell_df)
        if n_cells < 3:
            raise ValueError(
                f"Only {n_cells} unique grid cells found. "
                f"Reduce grid_size_m (current: {cfg.grid_size_m} m) or "
                "ensure sufficient spatial extent in the dataset."
            )

        # Step 3: deterministic shuffle
        shuffle_order = self._rng.permutation(n_cells)
        cell_df = cell_df.iloc[shuffle_order].reset_index(drop=True)

        # Optional: stratify by majority species before ratio assignment
        if cfg.stratify and "majority_species" in cell_df.columns:
            cell_df = self._stratified_order(cell_df)

        # Step 4: assign ratios
        labels = _assign_ratios(n_cells, cfg.train_ratio, cfg.val_ratio)
        cell_df["__split"] = labels

        # Step 5: enforce spatial buffer
        cell_df = self._enforce_buffer(cell_df, cfg.buffer_m)

        # Step 6: map cell → row indices in original df
        cell_to_split = dict(zip(cell_df["cell_id"], cell_df["__split"]))
        tree_split = df["__cell_id"].map(cell_to_split)

        indices: dict[str, NDArray[np.int64]] = {
            "train": np.where(tree_split == 0)[0].astype(np.int64),
            "val":   np.where(tree_split == 1)[0].astype(np.int64),
            "test":  np.where(tree_split == 2)[0].astype(np.int64),
        }

        # Explicit leakage check (post-hoc verification)
        self._explicit_leakage_check(df, indices, cfg.buffer_m)
        return indices

    def _stratified_order(self, cell_df: pd.DataFrame) -> pd.DataFrame:
        """Reorder cells so that species classes are interleaved.

        Uses a simple round-robin by majority species so that
        ratio-slicing results in roughly equal species representation
        per split.
        """
        species_groups = cell_df.groupby("majority_species", group_keys=False)
        sorted_parts = []
        group_iters = {
            sp: iter(grp.itertuples())
            for sp, grp in species_groups
        }
        n_total = len(cell_df)
        round_robin: list[pd.Series] = []
        species_keys = list(group_iters.keys())
        sp_idx = 0
        collected = 0
        while collected < n_total:
            key = species_keys[sp_idx % len(species_keys)]
            try:
                row = next(group_iters[key])
                round_robin.append(row.Index)
                collected += 1
            except StopIteration:
                species_keys.pop(sp_idx % len(species_keys))
                if not species_keys:
                    break
            sp_idx += 1
        # Reorder cell_df by round_robin index list
        return cell_df.loc[round_robin].reset_index(drop=True)

    def _enforce_buffer(
        self,
        cell_df: pd.DataFrame,
        buffer_m: float,
    ) -> pd.DataFrame:
        """Iteratively reassign test cells that violate the buffer to val.

        Parameters
        ----------
        cell_df:
            DataFrame with columns: cell_id, cx, cy, __split (0/1/2).
        buffer_m:
            Minimum allowed distance (m) between test and train centroids.

        Returns
        -------
        pd.DataFrame
            Updated cell_df with ``__split`` adjusted.

        Raises
        ------
        RuntimeError
            If violations persist after ``max_buffer_reassign_iters``.
        """
        if buffer_m == 0:
            return cell_df

        max_iters = self.config.max_buffer_reassign_iters

        for iteration in range(max_iters):
            train_mask = cell_df["__split"] == 0
            test_mask  = cell_df["__split"] == 2

            train_xy = cell_df.loc[train_mask, ["cx", "cy"]].to_numpy(np.float64)
            test_xy  = cell_df.loc[test_mask,  ["cx", "cy"]].to_numpy(np.float64)
            test_idx_in_df = cell_df.index[test_mask].to_numpy()

            violating = _check_leakage(train_xy, test_xy, buffer_m)

            if not violating:
                log.info(
                    "Buffer constraint satisfied after %d iteration(s). "
                    "%d test cells, %d train cells.",
                    iteration, test_mask.sum(), train_mask.sum(),
                )
                return cell_df

            # Reassign violating test cells → val
            bad_df_idx = test_idx_in_df[violating]
            cell_df.loc[bad_df_idx, "__split"] = 1   # → val
            log.debug(
                "Iter %d: reassigned %d test cells to val (buffer violation).",
                iteration, len(violating),
            )

        # Final check
        train_xy = cell_df.loc[cell_df["__split"] == 0, ["cx", "cy"]].to_numpy(np.float64)
        test_xy  = cell_df.loc[cell_df["__split"] == 2, ["cx", "cy"]].to_numpy(np.float64)
        remaining = _check_leakage(train_xy, test_xy, buffer_m)
        if remaining:
            raise RuntimeError(
                f"Spatial buffer of {buffer_m} m could not be satisfied after "
                f"{max_iters} iterations. "
                f"{len(remaining)} test cells still violate the buffer. "
                "Try increasing max_buffer_reassign_iters, reducing buffer_m, "
                "or increasing grid_size_m."
            )
        return cell_df

    def _explicit_leakage_check(
        self,
        df: pd.DataFrame,
        indices: dict[str, NDArray[np.int64]],
        buffer_m: float,
    ) -> None:
        """Post-hoc leakage verification at the tree level.

        Raises
        ------
        RuntimeError
            If any test-tree centroid is within ``buffer_m`` of a train-tree.
        """
        x = df["x"].to_numpy(np.float64)
        y = df["y"].to_numpy(np.float64)

        train_xy = np.column_stack([x[indices["train"]], y[indices["train"]]])
        test_xy  = np.column_stack([x[indices["test"]],  y[indices["test"]]])

        # Check for any index overlap (should never happen with cell-split)
        overlap_tv = np.intersect1d(indices["train"], indices["val"])
        overlap_tt = np.intersect1d(indices["train"], indices["test"])
        overlap_vt = np.intersect1d(indices["val"],   indices["test"])
        if len(overlap_tv) or len(overlap_tt) or len(overlap_vt):
            raise RuntimeError(
                "Split index overlap detected — trees appear in multiple "
                f"partitions: train∩val={len(overlap_tv)}, "
                f"train∩test={len(overlap_tt)}, "
                f"val∩test={len(overlap_vt)}."
            )

        if buffer_m > 0 and len(train_xy) > 0 and len(test_xy) > 0:
            min_d = _pairwise_min_dist(train_xy, test_xy)
            if min_d < buffer_m:
                raise RuntimeError(
                    f"Spatial leakage detected after split: minimum distance "
                    f"between train and test trees is {min_d:.1f} m, "
                    f"which violates the required buffer of {buffer_m:.1f} m. "
                    "Increase grid_size_m or buffer_m."
                )
            log.info(
                "Leakage check passed: min train–test distance = %.1f m "
                "(buffer = %.1f m).", min_d, buffer_m,
            )

    # ------------------------------------------------------------------
    # Alternative split strategies
    # ------------------------------------------------------------------

    def _block_split(
        self,
        coords: NDArray[np.float64],
    ) -> dict[str, NDArray[np.int64]]:
        """Block-based spatial partitioning on a 2-D grid.

        Assigns each cell a split based on a seeded shuffle of all cells
        and the configured ratios.  No buffer enforcement.

        Parameters
        ----------
        coords:
            (N, 2) array of (x, y) coordinates.

        Returns
        -------
        dict[str, NDArray[np.int64]]
        """
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords must be (N, 2), got {coords.shape}.")

        x, y = coords[:, 0], coords[:, 1]
        cell_ids = _cell_id(x, y, self.config.grid_size_m)
        unique_cells = np.unique(cell_ids)
        n_cells = len(unique_cells)

        rng = np.random.default_rng(self.config.seed)
        shuffled = rng.permutation(n_cells)
        cell_labels = _assign_ratios(
            n_cells, self.config.train_ratio, self.config.val_ratio
        )
        # Map shuffled → original cell order
        cell_split_map = dict(zip(unique_cells[shuffled], cell_labels))

        split_per_sample = np.array(
            [cell_split_map[c] for c in cell_ids], dtype=np.int8
        )
        return {
            "train": np.where(split_per_sample == 0)[0].astype(np.int64),
            "val":   np.where(split_per_sample == 1)[0].astype(np.int64),
            "test":  np.where(split_per_sample == 2)[0].astype(np.int64),
        }

    def _checkerboard_split(
        self,
        coords: NDArray[np.float64],
    ) -> dict[str, NDArray[np.int64]]:
        """Checkerboard spatial partitioning.

        Assigns cells based on (row + col) % 3 → {0=train, 1=val, 2=test}.
        Maximises spatial interleaving so that each partition is surrounded
        by the other two.

        Parameters
        ----------
        coords:
            (N, 2) array of (x, y) coordinates.

        Returns
        -------
        dict[str, NDArray[np.int64]]
        """
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords must be (N, 2), got {coords.shape}.")

        g = self.config.grid_size_m
        x, y = coords[:, 0], coords[:, 1]
        col = (np.floor(x / g) - np.floor(x / g).min()).astype(np.int64)
        row = (np.floor(y / g) - np.floor(y / g).min()).astype(np.int64)

        # Checkerboard pattern: (row + col) mod 3
        checker = ((row + col) % 3).astype(np.int8)

        return {
            "train": np.where(checker == 0)[0].astype(np.int64),
            "val":   np.where(checker == 1)[0].astype(np.int64),
            "test":  np.where(checker == 2)[0].astype(np.int64),
        }

    def _kmeans_spatial_split(
        self,
        coords: NDArray[np.float64],
    ) -> dict[str, NDArray[np.int64]]:
        """K-Means spatial cluster-based partitioning.

        Clusters all sample coordinates into K spatial clusters, then
        assigns clusters to train / val / test by the configured ratios.

        Parameters
        ----------
        coords:
            (N, 2) array of (x, y) coordinates.

        Returns
        -------
        dict[str, NDArray[np.int64]]

        Raises
        ------
        ImportError
            If scikit-learn is not installed.
        """
        try:
            from sklearn.cluster import KMeans  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for kmeans_spatial split. "
                "Install via: pip install scikit-learn"
            ) from exc

        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords must be (N, 2), got {coords.shape}.")

        N = len(coords)
        # Number of clusters: at least 10, at most N//5
        n_clusters = max(10, min(N // 5, 200))

        km = KMeans(
            n_clusters=n_clusters,
            random_state=self.config.seed,
            n_init=10,
        )
        cluster_labels = km.fit_predict(coords)   # (N,) ∈ {0..n_clusters-1}

        # Shuffle clusters deterministically then assign ratios
        rng = np.random.default_rng(self.config.seed)
        unique_clusters = np.unique(cluster_labels)
        shuffled_clusters = rng.permutation(unique_clusters)
        split_labels = _assign_ratios(
            len(shuffled_clusters), self.config.train_ratio, self.config.val_ratio
        )
        cluster_split_map = dict(zip(shuffled_clusters, split_labels))

        split_per_sample = np.array(
            [cluster_split_map[c] for c in cluster_labels], dtype=np.int8
        )
        return {
            "train": np.where(split_per_sample == 0)[0].astype(np.int64),
            "val":   np.where(split_per_sample == 1)[0].astype(np.int64),
            "test":  np.where(split_per_sample == 2)[0].astype(np.int64),
        }

    # ------------------------------------------------------------------
    # Validation / diagnostics
    # ------------------------------------------------------------------

    def validate_split(
        self,
        coords: NDArray[np.float64],
        split_indices: dict[str, NDArray[np.int64]],
    ) -> dict[str, float]:
        """Compute spatial diagnostic statistics across partitions.

        Reports minimum inter-partition distances (train–val, train–test,
        val–test) and partition size fractions.

        Parameters
        ----------
        coords:
            (N, 2) coordinate array.
        split_indices:
            Split index dict as returned by :meth:`split`.

        Returns
        -------
        dict[str, float]
            Keys:
            ``"min_dist_train_val"``, ``"min_dist_train_test"``,
            ``"min_dist_val_test"``, ``"frac_train"``, ``"frac_val"``,
            ``"frac_test"``.

        Raises
        ------
        ValueError
            If ``coords.shape[1] != 2``.
        """
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords must be (N, 2), got {coords.shape}.")

        N = len(coords)
        train_xy = coords[split_indices["train"]]
        val_xy   = coords[split_indices["val"]]
        test_xy  = coords[split_indices["test"]]

        stats: dict[str, float] = {
            "min_dist_train_val":  _pairwise_min_dist(train_xy, val_xy),
            "min_dist_train_test": _pairwise_min_dist(train_xy, test_xy),
            "min_dist_val_test":   _pairwise_min_dist(val_xy,   test_xy),
            "frac_train": len(split_indices["train"]) / N,
            "frac_val":   len(split_indices["val"])   / N,
            "frac_test":  len(split_indices["test"])  / N,
        }
        log.info(
            "Split diagnostics — train: %.1f%%  val: %.1f%%  test: %.1f%%  |  "
            "min_dist train–val: %.1f m  train–test: %.1f m  val–test: %.1f m",
            stats["frac_train"] * 100, stats["frac_val"] * 100,
            stats["frac_test"] * 100,
            stats["min_dist_train_val"], stats["min_dist_train_test"],
            stats["min_dist_val_test"],
        )
        return stats

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------

    def _log_split_summary(
        self,
        df: pd.DataFrame,
        indices: dict[str, NDArray[np.int64]],
    ) -> None:
        """Log per-partition tree count and species distribution."""
        N = len(df)
        for name in _SPLITS:
            n = len(indices[name])
            pct = 100.0 * n / N if N > 0 else 0.0
            if "species_label" in df.columns:
                species_counts = (
                    df.iloc[indices[name]]["species_label"].value_counts().to_dict()
                )
                log.info(
                    "Split '%s': %d trees (%.1f%%)  species_dist=%s",
                    name, n, pct, species_counts,
                )
            else:
                log.info("Split '%s': %d trees (%.1f%%)", name, n, pct)
