"""
multitask_head.py
=================
Multi-task prediction head operating on the fused feature vector.

Input tensor:  (B, D)   where D = fused_dim (default 256)

Output dict
-----------
"species"    : (B, num_classes)  — raw logits; NO softmax applied here
"height"     : (B, 1)            — predicted tree height in metres (no activation)
"crown"      : (B, 1)            — predicted crown area in m²      (no activation)
"agb"        : (B, 1)            — predicted above-ground biomass   (no activation)

Architecture (strict order)
---------------------------
    Shared trunk:
        Linear(D → 256)
        ReLU
        Dropout(0.4)
        Linear(256 → 128)
        ReLU

    Task-specific heads (no weight sharing):
        Species:    Linear(128 → num_classes)   — raw logits
        Height:     Linear(128 → 1)             — no activation
        Crown area: Linear(128 → 1)             — no activation
        AGB:        Linear(128 → 1)             — no activation

Design constraints
------------------
- No activation on regression outputs (caller decides post-processing).
- No softmax on classification output (use with CrossEntropy or FocalLoss).
- No loss logic inside this module.
- AMP-safe: no dtype forcing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MultiTaskHeadConfig:
    """Configuration for :class:`MultiTaskHead`.

    Attributes
    ----------
    fused_dim:
        Dimensionality of the input fused feature vector ``D``.
    num_classes:
        Number of tree species classes for the classification head.
    trunk_mid_dim:
        Hidden dimension of the first trunk layer (default 256).
    trunk_out_dim:
        Output dimension of the trunk passed to each task head (default 128).
    dropout:
        Dropout probability applied in the shared trunk (default 0.4).
    debug:
        Log tensor shapes during forward pass when True.
    """

    fused_dim: int = 256
    num_classes: int = 10
    trunk_mid_dim: int = 256
    trunk_out_dim: int = 128
    dropout: float = 0.4
    debug: bool = False

    def __post_init__(self) -> None:
        if self.fused_dim <= 0:
            raise ValueError(f"fused_dim must be > 0, got {self.fused_dim}.")
        if self.num_classes < 2:
            raise ValueError(
                f"num_classes must be ≥ 2, got {self.num_classes}."
            )
        if self.trunk_mid_dim <= 0 or self.trunk_out_dim <= 0:
            raise ValueError(
                f"trunk_mid_dim and trunk_out_dim must be > 0, "
                f"got {self.trunk_mid_dim}, {self.trunk_out_dim}."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"dropout must be in [0, 1), got {self.dropout}."
            )


# ---------------------------------------------------------------------------
# Multi-task head
# ---------------------------------------------------------------------------

class MultiTaskHead(nn.Module):
    """Multi-task prediction head for species classification and structural regression.

    Applies a shared two-layer trunk to the fused feature vector, then
    branches into four independent task-specific linear heads.

    Parameters
    ----------
    config:
        Validated :class:`MultiTaskHeadConfig` instance.

    Raises
    ------
    ValueError
        If any configuration constraint is violated (see
        :class:`MultiTaskHeadConfig`).
    ValueError
        On forward pass if ``fused.shape[-1] != config.fused_dim``.

    Examples
    --------
    >>> cfg = MultiTaskHeadConfig(fused_dim=256, num_classes=10)
    >>> head = MultiTaskHead(cfg)
    >>> f = torch.randn(8, 256)
    >>> out = head(f)
    >>> assert out["species"].shape == (8, 10)
    >>> assert out["height"].shape  == (8, 1)
    >>> assert out["crown"].shape   == (8, 1)
    >>> assert out["agb"].shape     == (8, 1)
    """

    def __init__(self, config: MultiTaskHeadConfig) -> None:
        super().__init__()
        self.config = config

        D   = config.fused_dim
        M   = config.trunk_mid_dim   # 256
        H   = config.trunk_out_dim   # 128
        p   = config.dropout         # 0.4
        C   = config.num_classes

        # ------------------------------------------------------------------
        # Shared trunk
        # Linear(D → M) → ReLU → Dropout(p) → Linear(M → H) → ReLU
        # ------------------------------------------------------------------
        self.trunk = nn.Sequential(
            nn.Linear(D, M),
            nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Linear(M, H),
            nn.ReLU(inplace=True),
        )

        # ------------------------------------------------------------------
        # Task-specific heads — independent weights, no sharing
        # ------------------------------------------------------------------
        # Classification: raw logits (B, C) — no softmax
        self.species_head = nn.Linear(H, C)

        # Regression: raw scalar outputs (B, 1) — no activation
        self.height_head     = nn.Linear(H, 1)
        self.crown_head      = nn.Linear(H, 1)
        self.agb_head        = nn.Linear(H, 1)

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """Kaiming uniform on trunk linears; Xavier uniform on task heads."""
        for module in self.trunk.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(
                    module.weight, mode="fan_in", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for head in (
            self.species_head,
            self.height_head,
            self.crown_head,
            self.agb_head,
        ):
            nn.init.xavier_uniform_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    # ------------------------------------------------------------------
    def forward(self, fused: Tensor) -> dict[str, Tensor]:
        """Produce multi-task predictions from the fused feature vector.

        Parameters
        ----------
        fused:
            Joint representation of shape ``(B, fused_dim)``.

        Returns
        -------
        dict[str, Tensor]
            ``"species"``  → ``(B, num_classes)`` raw logits  (no softmax)
            ``"height"``   → ``(B, 1)``           raw regression output
            ``"crown"``    → ``(B, 1)``            raw regression output
            ``"agb"``      → ``(B, 1)``            raw regression output

        Raises
        ------
        ValueError
            If ``fused.ndim != 2`` or ``fused.shape[1] != config.fused_dim``.
        """
        # ------------------------------------------------------------------
        # Input validation
        # ------------------------------------------------------------------
        if fused.ndim != 2:
            raise ValueError(
                f"Expected 2-D input (B, fused_dim), got {fused.ndim}-D tensor."
            )
        B, D = fused.shape
        if D != self.config.fused_dim:
            raise ValueError(
                f"Input feature dim={D} does not match "
                f"config.fused_dim={self.config.fused_dim}."
            )

        if self.config.debug:
            log.debug("MultiTaskHead — input: %s", fused.shape)

        # ------------------------------------------------------------------
        # Shared trunk
        # (B, D) → (B, trunk_out_dim=128)
        # ------------------------------------------------------------------
        trunk_out = self.trunk(fused)
        # trunk_out: (B, H)
        assert trunk_out.shape == (B, self.config.trunk_out_dim), (
            f"Trunk output shape mismatch: expected "
            f"({B}, {self.config.trunk_out_dim}), got {tuple(trunk_out.shape)}"
        )
        if self.config.debug:
            log.debug("MultiTaskHead — trunk output: %s", trunk_out.shape)

        # ------------------------------------------------------------------
        # Task-specific heads — independent, no activation on regression
        # ------------------------------------------------------------------

        # Species classification: (B, 128) → (B, num_classes)  — raw logits
        species = self.species_head(trunk_out)
        assert species.shape == (B, self.config.num_classes), (
            f"Species head shape: expected ({B}, {self.config.num_classes}), "
            f"got {tuple(species.shape)}"
        )

        # Height regression: (B, 128) → (B, 1)  — no activation
        height = self.height_head(trunk_out)
        assert height.shape == (B, 1), (
            f"Height head shape: expected ({B}, 1), got {tuple(height.shape)}"
        )

        # Crown area regression: (B, 128) → (B, 1)  — no activation
        crown = self.crown_head(trunk_out)
        assert crown.shape == (B, 1), (
            f"Crown head shape: expected ({B}, 1), got {tuple(crown.shape)}"
        )

        # AGB regression: (B, 128) → (B, 1)  — no activation
        agb = self.agb_head(trunk_out)
        assert agb.shape == (B, 1), (
            f"AGB head shape: expected ({B}, 1), got {tuple(agb.shape)}"
        )

        if self.config.debug:
            log.debug(
                "MultiTaskHead — species: %s  height: %s  crown: %s  agb: %s",
                species.shape, height.shape, crown.shape, agb.shape,
            )

        return {
            "species": species,   # (B, num_classes)  — raw logits
            "height":  height,    # (B, 1)
            "crown":   crown,     # (B, 1)
            "agb":     agb,       # (B, 1)
        }
