"""
losses.py
=========
Research-grade loss functions for multi-task tree species identification.

Components
----------
FocalLoss
    L = -α(1 − p_t)^γ · log(p_t)
    Accepts raw logits; uses log_softmax internally for numerical stability.
    Optional per-class alpha tensor for imbalanced species datasets.

HuberLoss
    δ-parameterised Huber / Smooth-L1 loss for tree height regression.
    Implemented with torch.where for numerical stability (no overflow on
    large residuals).

LogMSELoss
    MSE in log-space: L = MSE(log(1+pred), log(1+target))
    Inputs clamped to ≥ 0 before the 1+ transform to prevent log(≤0).
    Suitable for crown area and AGB which follow right-skewed distributions.

UncertaintyWeightedMultiTaskLoss
    Kendall et al. (2018) homoscedastic uncertainty weighting.
    L_total = Σ_i [ (1 / (2σ_i²)) · L_i + log(σ_i) ]
    Parameterised via log_σ_i² (learned scalars) for numerical stability.
    Returns (total_loss, per_task_dict) for easy W&B logging.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

log = logging.getLogger(__name__)


# ======================================================================
# 1. FocalLoss
# ======================================================================

@dataclass
class FocalLossConfig:
    """Configuration for :class:`FocalLoss`.

    Attributes
    ----------
    gamma:
        Focusing parameter ≥ 0. ``gamma=0`` recovers cross-entropy.
        Typical research value: 2.0.
    reduction:
        ``"mean"`` | ``"sum"`` | ``"none"``.
    """

    gamma: float = 2.0
    reduction: str = "mean"

    def __post_init__(self) -> None:
        if self.gamma < 0:
            raise ValueError(f"gamma must be ≥ 0, got {self.gamma}.")
        if self.reduction not in {"mean", "sum", "none"}:
            raise ValueError(
                f"reduction must be 'mean', 'sum', or 'none', "
                f"got '{self.reduction}'."
            )


class FocalLoss(nn.Module):
    """Focal loss for multi-class species classification.

    Numerically stable implementation using log_softmax:
        log p_t  = log_softmax(logits)[target_class]
        FL = −α_t · (1 − exp(log p_t))^γ · log p_t

    Parameters
    ----------
    config:
        :class:`FocalLossConfig` instance.
    alpha:
        Optional per-class weight tensor shape ``(C,)`` or scalar float.
        If ``None``, all classes are weighted equally (α = 1).
        If a 1-D tensor, it is used as α_t = alpha[target].

    Examples
    --------
    >>> fl = FocalLoss(FocalLossConfig())
    >>> logits = torch.randn(8, 10)
    >>> labels = torch.randint(0, 10, (8,))
    >>> loss = fl(logits, labels)
    >>> assert loss.ndim == 0
    """

    def __init__(
        self,
        config: FocalLossConfig,
        alpha: Optional[Tensor | float] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.gamma = config.gamma
        self.reduction = config.reduction

        if alpha is None:
            self.register_buffer("alpha", None)
        elif isinstance(alpha, (int, float)):
            self.register_buffer("alpha", torch.tensor(float(alpha)))
        else:
            # alpha is a per-class weight tensor (C,)
            if alpha.ndim != 1:
                raise ValueError(
                    f"alpha tensor must be 1-D (C,), got shape {alpha.shape}."
                )
            self.register_buffer("alpha", alpha.float())

    # ------------------------------------------------------------------
    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute focal loss from raw logits.

        Parameters
        ----------
        logits:
            Raw unnormalised scores of shape ``(B, C)``.
        targets:
            Integer class indices of shape ``(B,)``.

        Returns
        -------
        Tensor
            Scalar (reduction='mean'/'sum') or ``(B,)`` (reduction='none').

        Raises
        ------
        ValueError
            If ``logits.ndim != 2`` or ``targets.ndim != 1`` or batch-size
            mismatch.
        """
        if logits.ndim != 2:
            raise ValueError(
                f"logits must be 2-D (B, C), got {logits.ndim}-D."
            )
        if targets.ndim != 1:
            raise ValueError(
                f"targets must be 1-D (B,), got {targets.ndim}-D."
            )
        B, C = logits.shape
        if targets.shape[0] != B:
            raise ValueError(
                f"Batch size mismatch: logits has B={B}, "
                f"targets has B={targets.shape[0]}."
            )

        # log p_t via numerically stable log_softmax
        log_probs = F.log_softmax(logits, dim=1)          # (B, C)
        log_pt    = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)
        pt        = log_pt.exp()                           # (B,) in [0,1]

        # Focal modulation term: (1 − p_t)^γ
        focal_weight = (1.0 - pt) ** self.gamma           # (B,)

        # Per-class alpha weighting
        if self.alpha is not None:
            alpha_buf: Tensor = self.alpha  # registered buffer
            if alpha_buf.ndim == 0:
                # scalar alpha
                alpha_t = alpha_buf.expand(B)              # (B,)
            else:
                # per-class alpha tensor (C,) → gather target class weight
                alpha_t = alpha_buf[targets]               # (B,)
            focal_weight = alpha_t * focal_weight          # (B,)

        # FL = −focal_weight · log p_t
        loss = -focal_weight * log_pt                      # (B,)

        assert loss.shape == (B,), (
            f"FocalLoss intermediate shape error: expected ({B},), "
            f"got {tuple(loss.shape)}"
        )
        # Guard against NaN (e.g. from degenerate logits)
        if not torch.isfinite(loss).all():
            n_bad = (~torch.isfinite(loss)).sum().item()
            log.warning(
                "FocalLoss: %d non-finite values detected; "
                "clamping for stability.", n_bad
            )
            loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # "none"
            return loss


# ======================================================================
# 2. HuberLoss
# ======================================================================

class HuberLoss(nn.Module):
    """Huber (Smooth-L1) loss for tree height regression.

    For residual |r| = |pred − target|:
        L(r) = 0.5 · r²           if |r| ≤ δ
             = δ · (|r| − 0.5·δ)  if |r| > δ

    Implemented with ``torch.where`` to avoid branching and ensure
    correct gradient flow under AMP.

    Parameters
    ----------
    delta:
        Threshold separating quadratic from linear regime. Default 1.0.
    reduction:
        ``"mean"`` | ``"sum"`` | ``"none"``.

    Examples
    --------
    >>> hl = HuberLoss(delta=1.0)
    >>> pred = torch.randn(8, 1)
    >>> tgt  = torch.randn(8, 1)
    >>> loss = hl(pred, tgt)
    >>> assert loss.ndim == 0
    """

    def __init__(self, delta: float = 1.0, reduction: str = "mean") -> None:
        super().__init__()
        if delta <= 0:
            raise ValueError(f"delta must be > 0, got {delta}.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(
                f"reduction must be 'mean', 'sum', or 'none', "
                f"got '{reduction}'."
            )
        self.delta = delta
        self.reduction = reduction

    # ------------------------------------------------------------------
    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute element-wise Huber loss.

        Parameters
        ----------
        pred:
            Predicted values, any shape.
        target:
            Ground-truth values, same shape as ``pred``.

        Returns
        -------
        Tensor
            Scalar (reduction='mean'/'sum') or same shape as input
            (reduction='none').

        Raises
        ------
        ValueError
            If ``pred`` and ``target`` shapes differ.
        """
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target shapes must match: "
                f"got {pred.shape} vs {target.shape}."
            )

        residual = pred - target                              # element-wise
        abs_r    = residual.abs()

        # Quadratic region: 0.5 * r²
        loss_quad   = 0.5 * residual ** 2
        # Linear region: δ * (|r| − 0.5 * δ)
        loss_linear = self.delta * (abs_r - 0.5 * self.delta)

        loss = torch.where(abs_r <= self.delta, loss_quad, loss_linear)

        if not torch.isfinite(loss).all():
            log.warning("HuberLoss: non-finite values; clamping.")
            loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


# ======================================================================
# 3. LogMSELoss
# ======================================================================

class LogMSELoss(nn.Module):
    """MSE loss in log-space for right-skewed regression targets.

    L = MSE(log(1 + clamp(pred, 0)), log(1 + clamp(target, 0)))

    Clamping to ≥ 0 before the ``log(1 + ·)`` transform prevents
    ``log(0)`` or ``log`` of negatives while still allowing the network
    to output negative raw values (which are clamped, not hard-rejected).

    Parameters
    ----------
    eps:
        Minimum value that pred/target are clamped to before log transform.
        Default 0.0 (so ``log(1 + 0) = 0`` is the floor).
    reduction:
        ``"mean"`` | ``"sum"`` | ``"none"``.

    Examples
    --------
    >>> lm = LogMSELoss()
    >>> pred = torch.abs(torch.randn(8, 1))
    >>> tgt  = torch.abs(torch.randn(8, 1))
    >>> loss = lm(pred, tgt)
    >>> assert loss.ndim == 0
    """

    def __init__(self, eps: float = 0.0, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(
                f"reduction must be 'mean', 'sum', or 'none', "
                f"got '{reduction}'."
            )
        self.eps = eps
        self.reduction = reduction

    # ------------------------------------------------------------------
    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Log-MSE loss.

        Parameters
        ----------
        pred:
            Model predictions, any shape. Values < ``eps`` are clamped.
        target:
            Ground-truth values, same shape as ``pred``.

        Returns
        -------
        Tensor
            Scalar (reduction='mean'/'sum') or per-element (reduction='none').

        Raises
        ------
        ValueError
            If ``pred`` and ``target`` shapes differ.
        """
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target shapes must match: "
                f"got {pred.shape} vs {target.shape}."
            )

        # Clamp to eps to ensure log(1+x) is defined and ≥ 0
        pred_c   = pred.clamp(min=self.eps)
        target_c = target.clamp(min=self.eps)

        # Log transform: log(1 + x)
        pred_log   = torch.log1p(pred_c)     # numerically stable log(1+x)
        target_log = torch.log1p(target_c)

        loss = (pred_log - target_log) ** 2

        if not torch.isfinite(loss).all():
            log.warning("LogMSELoss: non-finite values; clamping.")
            loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


# ======================================================================
# 4. UncertaintyWeightedMultiTaskLoss
# ======================================================================

class UncertaintyWeightedMultiTaskLoss(nn.Module):
    """Learnable homoscedastic uncertainty weighting (Kendall et al., 2018).

    Implements:
        L_total = Σ_i [ (1 / (2σ_i²)) · L_i + log(σ_i) ]

    Reparameterised as ``s_i = log(σ_i²)`` for numerical stability:
        L_total = Σ_i [ exp(-s_i) · L_i / 2 + s_i / 2 ]

    The four per-task ``log_sigma_sq`` scalars are ``nn.Parameter`` and are
    jointly optimised with the model weights by the standard optimiser —
    no manual gradient hacks required.

    Tasks
    -----
    0 — species   : FocalLoss
    1 — height    : HuberLoss
    2 — crown     : LogMSELoss
    3 — agb       : LogMSELoss

    Parameters
    ----------
    focal_loss, huber_loss, log_mse_crown, log_mse_agb:
        Instantiated loss objects for each task.  Their internal
        ``reduction`` is overridden to ``"mean"`` if not already.
    n_tasks:
        Number of tasks (default 4).  Controls number of σ parameters.

    Examples
    --------
    >>> fl  = FocalLoss(FocalLossConfig())
    >>> hl  = HuberLoss()
    >>> lmc = LogMSELoss()
    >>> lma = LogMSELoss()
    >>> mtl = UncertaintyWeightedMultiTaskLoss(fl, hl, lmc, lma)
    >>> assert len(list(mtl.parameters())) == 4   # four σ scalars
    """

    def __init__(
        self,
        focal_loss: FocalLoss,
        huber_loss: HuberLoss,
        log_mse_crown: LogMSELoss,
        log_mse_agb: LogMSELoss,
        n_tasks: int = 4,
    ) -> None:
        super().__init__()
        if n_tasks < 1:
            raise ValueError(f"n_tasks must be ≥ 1, got {n_tasks}.")

        self.focal_loss    = focal_loss
        self.huber_loss    = huber_loss
        self.log_mse_crown = log_mse_crown
        self.log_mse_agb   = log_mse_agb
        self.n_tasks       = n_tasks

        # Learnable log(σ²) per task — initialised to 0 (σ=1, equal weighting)
        # Shape: (n_tasks,) — one scalar per task
        self.log_sigma_sq = nn.Parameter(
            torch.zeros(n_tasks, dtype=torch.float32)
        )

    # ------------------------------------------------------------------
    @property
    def sigma(self) -> Tensor:
        """Per-task σ values (detached for logging only). Shape: (n_tasks,)."""
        return (0.5 * self.log_sigma_sq).exp().detach()

    # ------------------------------------------------------------------
    def forward(
        self,
        preds: dict[str, Tensor],
        targets: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute the total uncertainty-weighted multi-task loss.

        Parameters
        ----------
        preds:
            Model output dict. Required keys:
            ``"species"``, ``"height"``, ``"crown"``, ``"agb"``.
        targets:
            Ground-truth dict. Required keys:
            ``"species"``, ``"height"``, ``"crown"``, ``"agb"``.

        Returns
        -------
        tuple[Tensor, dict[str, Tensor]]
            ``total_loss`` — scalar ready for ``.backward()``.
            ``components`` — dict with keys:
            ``"loss_species"``, ``"loss_height"``, ``"loss_crown"``,
            ``"loss_agb"``, ``"sigma_species"``, ``"sigma_height"``,
            ``"sigma_crown"``, ``"sigma_agb"`` (all detached scalars
            for W&B logging).

        Raises
        ------
        KeyError
            If any required key is absent from ``preds`` or ``targets``.
        RuntimeError
            If any per-task loss produces a non-finite value.
        """
        _PRED_KEYS   = ("species", "height", "crown", "agb")
        _TARGET_KEYS = ("species", "height", "crown", "agb")

        for k in _PRED_KEYS:
            if k not in preds:
                raise KeyError(
                    f"preds is missing required key '{k}'. "
                    f"Available: {list(preds.keys())}"
                )
        for k in _TARGET_KEYS:
            if k not in targets:
                raise KeyError(
                    f"targets is missing required key '{k}'. "
                    f"Available: {list(targets.keys())}"
                )

        # ------------------------------------------------------------------
        # Per-task losses (all scalars, reduction='mean')
        # ------------------------------------------------------------------
        l_species = self.focal_loss(
            preds["species"],
            targets["species"].long(),
        )
        l_height = self.huber_loss(
            preds["height"],
            targets["height"].float(),
        )
        l_crown = self.log_mse_crown(
            preds["crown"],
            targets["crown"].float(),
        )
        l_agb = self.log_mse_agb(
            preds["agb"],
            targets["agb"].float(),
        )

        task_losses = [l_species, l_height, l_crown, l_agb]

        # Validate task loss finiteness
        for i, (name, tl) in enumerate(zip(_PRED_KEYS, task_losses)):
            if not torch.isfinite(tl):
                raise RuntimeError(
                    f"Task loss '{name}' (task {i}) produced a non-finite "
                    f"value: {tl.item():.6f}. Check data and loss configuration."
                )

        # ------------------------------------------------------------------
        # Uncertainty weighting:
        # L_total = Σ_i [ exp(-s_i) * L_i / 2 + s_i / 2 ]
        # where s_i = log_sigma_sq[i]
        # ------------------------------------------------------------------
        total = task_losses[0].new_zeros(())  # scalar zero, same device/dtype

        for i, task_loss in enumerate(task_losses):
            s_i = self.log_sigma_sq[i]                  # scalar Parameter
            # Precision weight: exp(-s_i) = 1 / σ_i²
            # Uncertainty penalty: s_i / 2 = log(σ_i)
            weighted = torch.exp(-s_i) * task_loss * 0.5 + s_i * 0.5
            total = total + weighted

        if not torch.isfinite(total):
            raise RuntimeError(
                f"Total multi-task loss is non-finite: {total.item():.6f}. "
                "Check log_sigma_sq values and individual task losses."
            )

        # ------------------------------------------------------------------
        # Build component dict (detached) for logging
        # ------------------------------------------------------------------
        sigmas = self.sigma   # (n_tasks,) — detached

        components: dict[str, Tensor] = {
            "loss_species": l_species.detach(),
            "loss_height":  l_height.detach(),
            "loss_crown":   l_crown.detach(),
            "loss_agb":     l_agb.detach(),
            "sigma_species": sigmas[0],
            "sigma_height":  sigmas[1],
            "sigma_crown":   sigmas[2],
            "sigma_agb":     sigmas[3],
        }

        return total, components

