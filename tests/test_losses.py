"""
test_losses.py
==============
Unit tests for all loss functions in training/losses.py.

Validates:
- Output is a scalar (0-dim) tensor
- Loss is non-negative
- Gradient flows through all learnable sigma parameters
- Uncertainty weights are positive and finite

NOTE: Tests pending — awaiting loss module implementation.
"""

from __future__ import annotations

import pytest
import torch


BATCH       = 8
NUM_SPECIES = 10


@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_focal_loss_scalar() -> None:
    from training.losses import FocalLoss, FocalLossConfig
    loss_fn = FocalLoss(FocalLossConfig())
    logits = torch.randn(BATCH, NUM_SPECIES)
    labels = torch.randint(0, NUM_SPECIES, (BATCH,))
    loss = loss_fn(logits, labels)
    assert loss.ndim == 0
    assert loss.item() >= 0.0


@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_huber_loss_scalar() -> None:
    from training.losses import HuberLoss
    loss_fn = HuberLoss(delta=1.0)
    pred = torch.randn(BATCH, 1)
    tgt  = torch.randn(BATCH, 1)
    loss = loss_fn(pred, tgt)
    assert loss.ndim == 0
    assert loss.item() >= 0.0


@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_log_mse_loss_scalar() -> None:
    from training.losses import LogMSELoss
    loss_fn = LogMSELoss()
    pred = torch.abs(torch.randn(BATCH, 1)) + 0.1
    tgt  = torch.abs(torch.randn(BATCH, 1)) + 0.1
    loss = loss_fn(pred, tgt)
    assert loss.ndim == 0
    assert loss.item() >= 0.0


@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_uncertainty_weighted_loss_gradient_flow() -> None:
    from training.losses import (
        FocalLoss, FocalLossConfig,
        HuberLoss, LogMSELoss,
        UncertaintyWeightedMultiTaskLoss,
    )
    fl  = FocalLoss(FocalLossConfig())
    hl  = HuberLoss()
    lmc = LogMSELoss()
    lma = LogMSELoss()
    mtl = UncertaintyWeightedMultiTaskLoss(fl, hl, lmc, lma)

    sigma_params = list(mtl.parameters())
    assert len(sigma_params) == 4, "Expected 4 learnable sigma parameters."

    preds = {
        "species_logits": torch.randn(BATCH, NUM_SPECIES),
        "height":         torch.abs(torch.randn(BATCH, 1)),
        "crown_area":     torch.abs(torch.randn(BATCH, 1)) + 0.1,
        "agb":            torch.abs(torch.randn(BATCH, 1)) + 0.1,
    }
    targets = {
        "species_label": torch.randint(0, NUM_SPECIES, (BATCH,)),
        "height":        torch.abs(torch.randn(BATCH, 1)),
        "crown_area":    torch.abs(torch.randn(BATCH, 1)) + 0.1,
        "agb":           torch.abs(torch.randn(BATCH, 1)) + 0.1,
    }
    total_loss, per_task = mtl(preds, targets)
    total_loss.backward()

    for p in sigma_params:
        assert p.grad is not None, "Sigma parameter has no gradient."
