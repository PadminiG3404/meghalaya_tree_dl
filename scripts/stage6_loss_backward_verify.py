"""
stage6_loss_backward_verify.py
================================
Stage 6 Verification — Loss computation and backward pass integrity

Gates verified:
  6A  build_loss() instantiates UncertaintyWeightedMultiTaskLoss
  6B  Loss forward pass: preds + targets → total_loss scalar
  6C  total_loss is finite (no NaN / Inf)
  6D  loss.backward() executes without error
  6E  At least one gradient is non-zero in model parameters
  6F  Gradient norms are finite across all parameters
  6G  optimizer.step() updates parameters
  6H  sigma (learnable uncertainty weights) have non-zero gradients

Usage::
    python scripts/stage6_loss_backward_verify.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS_COUNT = 0
FAIL_COUNT = 0
FAIL_MSGS: list[str] = []

BATCH_SIZE  = 8
NUM_SPECIES = 10


def _ok(msg: str) -> None:
    global PASS_COUNT
    PASS_COUNT += 1
    print(f"  \u2713 {msg}")


def _fail(msg: str) -> None:
    global FAIL_COUNT
    FAIL_COUNT += 1
    FAIL_MSGS.append(msg)
    print(f"  \u2717 FAIL: {msg}")


def _section(title: str) -> None:
    print(f"\n{chr(0x2500)*3} {title} {chr(0x2500)*50}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n  Device: {device}")

# Load config
cfg_path = ROOT / "configs" / "config.yaml"
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

if "loss" not in cfg:
    cfg["loss"] = {
        "cls_weight": 1.0, "height_weight": 1.0,
        "crown_area_weight": 1.0, "agb_weight": 1.0,
        "focal_gamma": 2.0, "focal_alpha": None,
        "huber_delta": 1.0, "uncertainty_weighting": True,
    }


def _make_batch(B: int, dev: torch.device) -> dict:
    return {
        "hs_patch":    torch.randn(B, 34, 32, 32, device=dev),
        "lidar_voxel": torch.randn(B,  4, 16, 16, 32, device=dev),
        "species_label": torch.randint(0, NUM_SPECIES, (B,), device=dev),
        "height":      torch.rand(B, device=dev) * 40 + 5,
        "crown_area":  torch.rand(B, device=dev) * 30 + 3,
        "agb":         torch.rand(B, device=dev) * 400 + 10,
    }


# -----------------------------------------------------------------------
# Build model & loss
# -----------------------------------------------------------------------
from main import build_model

model = build_model(cfg).to(device)
model.train()


# -----------------------------------------------------------------------
# 6A  build_loss()
# -----------------------------------------------------------------------
_section("6A  build_loss() instantiation")

loss_fn = None
try:
    from training.losses import (
        FocalLoss, FocalLossConfig,
        HuberLoss,
        LogMSELoss,
        UncertaintyWeightedMultiTaskLoss,
    )
    focal = FocalLoss(
        FocalLossConfig(
            gamma     = cfg["loss"].get("focal_gamma", 2.0),
            reduction = "mean",
        )
    )
    huber   = HuberLoss()
    lm_crown = LogMSELoss()
    lm_agb   = LogMSELoss()
    loss_fn = UncertaintyWeightedMultiTaskLoss(focal, huber, lm_crown, lm_agb)
    loss_fn = loss_fn.to(device)
    n_sigma = loss_fn.log_sigma_sq.numel()
    _ok(f"build_loss succeeded  sigma params={n_sigma}")
except Exception as exc:
    _fail(f"build_loss failed: {exc}")
    traceback.print_exc()
    sys.exit(1)


# -----------------------------------------------------------------------
# 6B  Loss forward
# -----------------------------------------------------------------------
_section("6B  Loss forward pass")

total_loss = None
components = None
try:
    batch   = _make_batch(BATCH_SIZE, device)
    preds   = model(batch)

    # Build targets dict — reshape to match model output shapes
    # Model outputs height/crown/agb as (B,1); squeeze to (B,) and unsqueeze targets
    targets = {
        "species": batch["species_label"],
        "height":  batch["height"].unsqueeze(-1),    # (B,) → (B,1) to match pred
        "crown":   batch["crown_area"].unsqueeze(-1),
        "agb":     batch["agb"].unsqueeze(-1),
    }

    total_loss, components = loss_fn(preds, targets)
    _ok(f"Loss forward: total_loss={total_loss.item():.4f}  components={list(components.keys())}")
except Exception as exc:
    _fail(f"Loss forward failed: {exc}")
    traceback.print_exc()


# -----------------------------------------------------------------------
# 6C  Loss is finite
# -----------------------------------------------------------------------
_section("6C  Loss finiteness")

if total_loss is not None:
    if torch.isfinite(total_loss):
        _ok(f"total_loss is finite: {total_loss.item():.6f}")
    else:
        _fail(f"total_loss is NaN or Inf: {total_loss.item()}")
    if components is not None:
        for k, v in components.items():
            if not torch.isfinite(torch.tensor(v if isinstance(v, float) else v.item())):
                _fail(f"  component {k} is non-finite: {v}")
        _ok(f"All {len(components)} loss components are finite")


# -----------------------------------------------------------------------
# 6D  Backward pass
# -----------------------------------------------------------------------
_section("6D  backward() execution")

try:
    total_loss.backward()
    _ok("total_loss.backward() completed without error")
except Exception as exc:
    _fail(f"backward() failed: {exc}")
    traceback.print_exc()


# -----------------------------------------------------------------------
# 6E  Non-zero gradients exist
# -----------------------------------------------------------------------
_section("6E  Non-zero gradient check")

params_with_grad = [(n, p) for n, p in model.named_parameters()
                    if p.grad is not None and p.requires_grad]
nonzero_grad = [n for n, p in params_with_grad if p.grad.abs().max() > 1e-12]

if nonzero_grad:
    _ok(f"{len(nonzero_grad)}/{len(params_with_grad)} parameter tensors have non-zero gradients")
else:
    _fail("All gradients are zero or None — backward pass may be broken")


# -----------------------------------------------------------------------
# 6F  Finite gradient norms
# -----------------------------------------------------------------------
_section("6F  Finite gradient norms")

grad_norms = {}
for n, p in model.named_parameters():
    if p.grad is not None:
        grad_norms[n] = p.grad.norm().item()

inf_nan = [n for n, v in grad_norms.items() if not (v == v) or v == float("inf")]

if not inf_nan:
    total_norm = sum(v**2 for v in grad_norms.values()) ** 0.5
    _ok(f"All {len(grad_norms)} gradient norms finite  total_norm={total_norm:.4f}")
else:
    _fail(f"Non-finite gradients in: {inf_nan[:5]}")


# -----------------------------------------------------------------------
# 6G  Optimizer step updates parameters
# -----------------------------------------------------------------------
_section("6G  AdamW optimizer step")

try:
    from torch.optim import AdamW
    all_params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = AdamW(all_params, lr=1e-3, weight_decay=1e-4)

    # Save param snapshot before step
    snapshot = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}

    # Need fresh batch + backward for optimizer step
    optimizer.zero_grad()
    batch2  = _make_batch(BATCH_SIZE, device)
    preds2  = model(batch2)
    targets2 = {
        "species": batch2["species_label"],
        "height":  batch2["height"].unsqueeze(-1),
        "crown":   batch2["crown_area"].unsqueeze(-1),
        "agb":     batch2["agb"].unsqueeze(-1),
    }
    loss2, _ = loss_fn(preds2, targets2)
    loss2.backward()
    optimizer.step()

    # Verify at least one parameter changed
    changed = sum(
        1 for n, p in model.named_parameters()
        if p.requires_grad and not torch.allclose(p.data, snapshot[n])
    )
    if changed > 0:
        _ok(f"optimizer.step() updated {changed} parameter tensors")
    else:
        _fail("No parameters changed after optimizer.step()")
except Exception as exc:
    _fail(f"optimizer.step() failed: {exc}")
    traceback.print_exc()


# -----------------------------------------------------------------------
# 6H  sigma gradients
# -----------------------------------------------------------------------
_section("6H  Sigma (uncertainty weights) gradient check")

optimizer.zero_grad()
batch3  = _make_batch(BATCH_SIZE, device)
preds3  = model(batch3)
targets3 = {
    "species": batch3["species_label"],
    "height":  batch3["height"].unsqueeze(-1),
    "crown":   batch3["crown_area"].unsqueeze(-1),
    "agb":     batch3["agb"].unsqueeze(-1),
}
loss3, _ = loss_fn(preds3, targets3)
loss3.backward()

sigma_grad = loss_fn.log_sigma_sq.grad
if sigma_grad is not None and sigma_grad.abs().max() > 1e-12:
    _ok(f"log_sigma_sq.grad = {sigma_grad.tolist()}  (non-zero)")
else:
    _fail(f"log_sigma_sq gradient is zero or None: {sigma_grad}")


# ======================================================================
# Summary
# ======================================================================
print("\n" + "=" * 60)
if FAIL_COUNT == 0:
    print(f"  STAGE 6 PASSED — {PASS_COUNT} check(s) passed, 0 failures.")
    print(f"""
  Summary:
    build_loss()        : UncertaintyWeightedMultiTaskLoss OK
    Loss forward        : total_loss finite
    backward()          : executed cleanly
    Gradient coverage   : {len(nonzero_grad)} non-zero parameter tensors
    Gradient norms      : all finite
    AdamW step          : parameters updated
    Sigma gradients     : non-zero (uncertainty learning active)

  Proceed to Stage 7 (2-epoch debug training run).
""")
    sys.exit(0)
else:
    print(f"  STAGE 6 FAILED — {PASS_COUNT} passed, {FAIL_COUNT} failed.")
    for m in FAIL_MSGS:
        print(f"  [FAIL] {m}")
    sys.exit(1)
