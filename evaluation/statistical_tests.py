"""
statistical_tests.py
====================
Statistical significance testing utilities for comparing model performance
and validating result reliability.

Components
----------
McnemarTest
    Non-parametric test comparing two classifiers on paired nominal outcomes.
    Used to determine whether the difference in species classification accuracy
    between two models is statistically significant (α = 0.05).

WilcoxonTest
    Wilcoxon signed-rank test for paired regression error comparisons across
    spatial blocks (e.g. height / AGB RMSE from two models).

BootstrapCI
    Non-parametric bootstrap confidence intervals for any scalar metric.
    Returns (lower, upper) bounds at a configurable confidence level.

All tests log their n, statistic, p-value, and decision as structured dicts
compatible with W&B logging.

NOTE: Implementation pending — awaiting module instruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray


# ======================================================================
# McnemarTest
# ======================================================================

@dataclass
class McnemarResult:
    """Result container for McNemar's test.

    Attributes
    ----------
    n_discordant:
        Total number of discordant prediction pairs (b + c).
    statistic:
        Chi-squared test statistic (with continuity correction).
    p_value:
        Two-sided p-value.
    reject_null:
        Whether to reject H₀ at the configured alpha level.
    alpha:
        Significance level used for the decision.
    """

    n_discordant: int
    statistic: float
    p_value: float
    reject_null: bool
    alpha: float


class McnemarTest:
    """McNemar's test for paired nominal classification comparison.

    Parameters
    ----------
    alpha:
        Significance level for rejecting the null hypothesis. Default 0.05.
    continuity_correction:
        Whether to apply the Edwards continuity correction (recommended
        when n_discordant < 25).

    Examples
    --------
    >>> test = McnemarTest(alpha=0.05)
    >>> preds_a = np.array([1, 0, 1, 1, 0, 1])   # model A predictions
    >>> preds_b = np.array([1, 1, 0, 1, 0, 1])   # model B predictions
    >>> labels  = np.array([1, 0, 1, 0, 0, 1])   # ground truth
    >>> result = test.run(preds_a, preds_b, labels)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        continuity_correction: bool = True,
    ) -> None:
        raise NotImplementedError(
            "McnemarTest: awaiting implementation instruction."
        )

    def run(
        self,
        preds_a: NDArray[np.int64],
        preds_b: NDArray[np.int64],
        labels: NDArray[np.int64],
    ) -> McnemarResult:
        """Execute McNemar's test.

        Parameters
        ----------
        preds_a:
            Predicted class indices from model A, shape ``(N,)``.
        preds_b:
            Predicted class indices from model B, shape ``(N,)``.
        labels:
            Ground-truth class indices, shape ``(N,)``.

        Returns
        -------
        McnemarResult

        Raises
        ------
        ValueError
            If any input array has different length.
        """
        raise NotImplementedError


# ======================================================================
# WilcoxonTest
# ======================================================================

@dataclass
class WilcoxonResult:
    """Result container for the Wilcoxon signed-rank test.

    Attributes
    ----------
    n_pairs:
        Number of paired observations after removing ties.
    statistic:
        Wilcoxon W statistic.
    p_value:
        Two-sided asymptotic p-value.
    reject_null:
        Whether H₀ is rejected at the configured alpha level.
    alpha:
        Significance level used for the decision.
    effect_size_r:
        Effect size r = Z / sqrt(N) for interpretability reporting.
    """

    n_pairs: int
    statistic: float
    p_value: float
    reject_null: bool
    alpha: float
    effect_size_r: float


class WilcoxonTest:
    """Wilcoxon signed-rank test for paired regression error comparison.

    Parameters
    ----------
    alpha:
        Significance level. Default 0.05.

    Examples
    --------
    >>> test = WilcoxonTest(alpha=0.05)
    >>> errors_a = np.abs(np.random.randn(50))
    >>> errors_b = np.abs(np.random.randn(50))
    >>> result = test.run(errors_a, errors_b)
    """

    def __init__(self, alpha: float = 0.05) -> None:
        raise NotImplementedError(
            "WilcoxonTest: awaiting implementation instruction."
        )

    def run(
        self,
        errors_a: NDArray[np.float64],
        errors_b: NDArray[np.float64],
    ) -> WilcoxonResult:
        """Execute the Wilcoxon signed-rank test on paired error arrays.

        Parameters
        ----------
        errors_a:
            Per-sample absolute errors for model A, shape ``(N,)``.
        errors_b:
            Per-sample absolute errors for model B, shape ``(N,)``.

        Returns
        -------
        WilcoxonResult

        Raises
        ------
        ValueError
            If ``errors_a`` and ``errors_b`` have different lengths.
        """
        raise NotImplementedError


# ======================================================================
# BootstrapCI
# ======================================================================

@dataclass
class BootstrapCIResult:
    """Result container for bootstrap confidence intervals.

    Attributes
    ----------
    estimate:
        Point estimate (metric value on the full sample).
    lower:
        Lower bound of the confidence interval.
    upper:
        Upper bound of the confidence interval.
    confidence_level:
        Requested confidence level (e.g. 0.95).
    n_bootstrap:
        Number of bootstrap resamples used.
    """

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    n_bootstrap: int


class BootstrapCI:
    """Non-parametric bootstrap confidence interval estimator.

    Parameters
    ----------
    n_bootstrap:
        Number of resampling iterations. Minimum 1000 recommended.
    confidence_level:
        Desired confidence level (e.g. 0.95 for 95% CI).
    seed:
        Random seed for reproducible bootstrap draws.

    Examples
    --------
    >>> bci = BootstrapCI(n_bootstrap=2000, confidence_level=0.95, seed=42)
    >>> preds = np.array([0, 1, 1, 0, 1, 0])
    >>> labels = np.array([0, 1, 0, 0, 1, 1])
    >>> from sklearn.metrics import f1_score
    >>> metric_fn = lambda p, l: f1_score(l, p, average="macro")
    >>> result = bci.run(preds, labels, metric_fn)
    """

    def __init__(
        self,
        n_bootstrap: int = 2000,
        confidence_level: float = 0.95,
        seed: int = 42,
    ) -> None:
        raise NotImplementedError(
            "BootstrapCI: awaiting implementation instruction."
        )

    def run(
        self,
        preds: NDArray,
        labels: NDArray,
        metric_fn: Callable[[NDArray, NDArray], float],
    ) -> BootstrapCIResult:
        """Compute bootstrap confidence interval for an arbitrary metric.

        Parameters
        ----------
        preds:
            Model predictions, shape ``(N,)`` or ``(N, C)``.
        labels:
            Ground-truth values, shape ``(N,)``.
        metric_fn:
            Callable that takes ``(preds, labels)`` and returns a scalar
            float metric (e.g. F1-macro, RMSE).

        Returns
        -------
        BootstrapCIResult

        Raises
        ------
        ValueError
            If ``preds`` and ``labels`` have different first-dimension lengths.
        """
        raise NotImplementedError
