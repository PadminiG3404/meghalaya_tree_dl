"""
metrics.py
==========
Modular metric calculation for classification and regression tasks.

All metrics are implemented as stateful accumulators that collect
per-batch predictions and compute final scores at epoch end, matching
the TorchMetrics pattern without the dependency.

Classification metrics
----------------------
- Overall Accuracy (OA)
- F1-macro / F1-per-class
- Cohen's Kappa
- Confusion matrix

Regression metrics (per structural parameter)
---------------------------------------------
- MAE  — Mean Absolute Error
- RMSE — Root Mean Squared Error
- R²   — Coefficient of determination
- MAPE — Mean Absolute Percentage Error (where target > 0)

NOTE: Implementation pending — awaiting module instruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor


# ======================================================================
# ClassificationMetrics
# ======================================================================

class ClassificationMetrics:
    """Stateful accumulator for multi-class species classification metrics.

    Parameters
    ----------
    num_classes:
        Total number of species classes.
    class_names:
        Optional list of human-readable class labels for reporting.

    Usage
    -----
    ::
        metrics = ClassificationMetrics(num_classes=10)
        for preds, labels in val_batches:
            metrics.update(preds, labels)
        report = metrics.compute()
        metrics.reset()

    Raises
    ------
    AssertionError
        If ``preds`` and ``labels`` have differing batch sizes.
    """

    def __init__(
        self,
        num_classes: int,
        class_names: Optional[list[str]] = None,
    ) -> None:
        raise NotImplementedError(
            "ClassificationMetrics: awaiting implementation instruction."
        )

    def update(self, preds: Tensor, labels: Tensor) -> None:
        """Accumulate predictions for one batch.

        Parameters
        ----------
        preds:
            Predicted class logits ``(B, C)`` or class indices ``(B,)``.
        labels:
            Ground-truth integer class labels ``(B,)``.
        """
        raise NotImplementedError

    def compute(self) -> dict[str, float | NDArray[np.float64]]:
        """Compute all classification metrics from accumulated state.

        Returns
        -------
        dict containing:
            ``"oa"``              — float
            ``"f1_macro"``        — float
            ``"f1_per_class"``    — NDArray (num_classes,)
            ``"kappa"``           — float
            ``"confusion_matrix"``— NDArray (num_classes, num_classes)

        Raises
        ------
        RuntimeError
            If called before any :meth:`update` calls.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Clear all accumulated state for a new evaluation pass."""
        raise NotImplementedError


# ======================================================================
# RegressionMetrics
# ======================================================================

class RegressionMetrics:
    """Stateful accumulator for single-target regression metrics.

    Parameters
    ----------
    name:
        Human-readable name of the regression target (for logging).
        E.g. ``"height"`` | ``"crown_area"`` | ``"agb"``.

    Usage
    -----
    ::
        metrics = RegressionMetrics(name="height")
        for pred, tgt in val_batches:
            metrics.update(pred, tgt)
        report = metrics.compute()
        metrics.reset()
    """

    def __init__(self, name: str) -> None:
        raise NotImplementedError(
            "RegressionMetrics: awaiting implementation instruction."
        )

    def update(self, pred: Tensor, target: Tensor) -> None:
        """Accumulate predictions for one batch.

        Parameters
        ----------
        pred:
            Model predictions of shape ``(B, 1)`` or ``(B,)``.
        target:
            Ground-truth values of shape ``(B, 1)`` or ``(B,)``.
        """
        raise NotImplementedError

    def compute(self) -> dict[str, float]:
        """Compute all regression metrics from accumulated state.

        Returns
        -------
        dict containing:
            ``"{name}_mae"``   — float
            ``"{name}_rmse"``  — float
            ``"{name}_r2"``    — float
            ``"{name}_mape"``  — float (excludes zero targets)
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Clear all accumulated state."""
        raise NotImplementedError


# ======================================================================
# MultiTaskMetrics
# ======================================================================

class MultiTaskMetrics:
    """Composite metric tracker aggregating all four task metrics.

    Wraps one :class:`ClassificationMetrics` and three
    :class:`RegressionMetrics` instances (height, crown_area, agb).

    Parameters
    ----------
    num_species:
        Number of tree species classes.
    class_names:
        Optional species label list.

    Usage
    -----
    ::
        mt_metrics = MultiTaskMetrics(num_species=10)
        for batch_preds, batch_targets in val_loader:
            mt_metrics.update(batch_preds, batch_targets)
        full_report = mt_metrics.compute()
        mt_metrics.reset()
    """

    def __init__(
        self,
        num_species: int,
        class_names: Optional[list[str]] = None,
    ) -> None:
        raise NotImplementedError(
            "MultiTaskMetrics: awaiting implementation instruction."
        )

    def update(
        self,
        preds: dict[str, Tensor],
        targets: dict[str, Tensor],
    ) -> None:
        """Accumulate predictions for one batch.

        Parameters
        ----------
        preds:
            Model output dict with keys ``"species_logits"``,
            ``"height"``, ``"crown_area"``, ``"agb"``.
        targets:
            Ground-truth dict with keys ``"species_label"``,
            ``"height"``, ``"crown_area"``, ``"agb"``.
        """
        raise NotImplementedError

    def compute(self) -> dict[str, float | NDArray[np.float64]]:
        """Return aggregated metrics from all tasks.

        Returns
        -------
        dict
            Merged dict from all individual metric :meth:`compute` calls,
            prefixed by task name where ambiguous.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Reset all internal metric accumulators."""
        raise NotImplementedError
