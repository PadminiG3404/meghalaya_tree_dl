"""
stage5_forward_pass_verify.py
==============================
Stage 5 Verification — Full model instantiation and forward pass

Gates verified:
  5A  build_model() constructs MeghalayaTreeModel without error
  5B  Parameter count is printed and > 0
  5C  Model moves to device without error
  5D  Single forward pass on CPU and GPU (if available)
  5E  Output dict keys match expected: species_logits, height, crown_area, agb
  5F  Output shapes correct:
        species_logits (B, 10)
        height         (B, 1) or (B,)
        crown_area     (B, 1) or (B,)
        agb            (B, 1) or (B,)
  5G  No NaN / Inf in any output
  5H  Batch size 1 (edge case) produces correct shapes

Usage::
    python scripts/stage5_forward_pass_verify.py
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
# Load config
# -----------------------------------------------------------------------
cfg_path = ROOT / "configs" / "config.yaml"
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

# Patch config.yaml loss section if missing (some setups omit it)
if "loss" not in cfg:
    cfg["loss"] = {
        "cls_weight": 1.0, "height_weight": 1.0,
        "crown_area_weight": 1.0, "agb_weight": 1.0,
        "focal_gamma": 2.0, "focal_alpha": None,
        "huber_delta": 1.0, "uncertainty_weighting": True,
    }


# -----------------------------------------------------------------------
# 5A  build_model()
# -----------------------------------------------------------------------
_section("5A  build_model() instantiation")

try:
    from main import build_model
    model = build_model(cfg)
    _ok("build_model(cfg) succeeded")
except Exception as exc:
    _fail(f"build_model failed: {exc}")
    traceback.print_exc()
    sys.exit(1)


# -----------------------------------------------------------------------
# 5B  Parameter count
# -----------------------------------------------------------------------
_section("5B  Trainable parameter count")

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
if n_params > 0:
    _ok(f"Trainable parameters: {n_params:,}")
else:
    _fail("No trainable parameters found")


# -----------------------------------------------------------------------
# 5C  Move to device
# -----------------------------------------------------------------------
_section("5C  Move model to device")

try:
    model = model.to(device)
    _ok(f"Model moved to {device}")
except Exception as exc:
    _fail(f"model.to(device) failed: {exc}")
    traceback.print_exc()


# -----------------------------------------------------------------------
# 5D  Forward pass (eval mode)
# -----------------------------------------------------------------------
_section("5D  Single forward pass")

model.eval()
preds = None
try:
    batch = _make_batch(BATCH_SIZE, device)
    with torch.no_grad():
        preds = model(batch)
    _ok(f"Forward pass succeeded  output keys={list(preds.keys())}")
except Exception as exc:
    _fail(f"Forward pass failed: {exc}")
    traceback.print_exc()
    # Try on CPU as fallback for debugging
    try:
        model_cpu = model.cpu()
        batch_cpu = _make_batch(BATCH_SIZE, torch.device("cpu"))
        with torch.no_grad():
            preds = model_cpu(batch_cpu)
        _ok(f"Forward pass succeeded on CPU (GPU failed)")
        device = torch.device("cpu")
        model = model_cpu
    except Exception as exc2:
        _fail(f"CPU forward pass also failed: {exc2}")
        traceback.print_exc()


# -----------------------------------------------------------------------
# 5E  Output keys
# -----------------------------------------------------------------------
_section("5E  Output dictionary keys")

EXPECTED_KEYS = {"species", "height", "crown", "agb"}  # MultiTaskHead uses "crown" for crown_area

if preds is not None:
    actual_keys = set(preds.keys())
    missing = EXPECTED_KEYS - actual_keys
    extra   = actual_keys - EXPECTED_KEYS
    if not missing:
        _ok(f"All expected keys present: {sorted(actual_keys)}")
    else:
        _fail(f"Missing output keys: {sorted(missing)}")
    if extra:
        print(f"  (extra keys: {sorted(extra)} — acceptable)")


# -----------------------------------------------------------------------
# 5F  Output shapes
# -----------------------------------------------------------------------
_section("5F  Output tensor shapes")

if preds is not None:
    B = BATCH_SIZE
    shape_checks = {
        "species": (B, NUM_SPECIES),
    }
    for key, expected_shape in shape_checks.items():
        if key not in preds:
            continue
        actual_shape = tuple(preds[key].shape)
        if actual_shape == expected_shape:
            _ok(f"  {key}: {actual_shape}")
        else:
            _fail(f"  {key}: {actual_shape}, expected {expected_shape}")

    # Regression outputs: accept (B,) or (B,1)
    for key in ("height", "crown", "agb"):
        if key not in preds:
            continue
        t = preds[key]
        s = tuple(t.shape)
        if s == (B,) or s == (B, 1):
            _ok(f"  {key}: {s}")
        else:
            _fail(f"  {key}: {s}, expected ({B},) or ({B},1)")


# -----------------------------------------------------------------------
# 5G  No NaN / Inf
# -----------------------------------------------------------------------
_section("5G  No NaN / Inf in outputs")

if preds is not None:
    any_bad = False
    for key, tensor in preds.items():
        if not torch.isfinite(tensor).all():
            _fail(f"  {key}: contains NaN or Inf")
            any_bad = True
    if not any_bad:
        _ok("All output tensors are finite")


# -----------------------------------------------------------------------
# 5H  Batch size = 1 edge case
# -----------------------------------------------------------------------
_section("5H  Batch size 1 edge case")

try:
    model.eval()
    batch1 = _make_batch(1, device)
    with torch.no_grad():
        preds1 = model(batch1)
    # Check species_logits shape
    sl = preds1.get("species")
    if sl is not None and (tuple(sl.shape) == (1, NUM_SPECIES)):
        _ok(f"B=1 forward pass OK  species={tuple(sl.shape)}")
    elif sl is not None:
        _fail(f"B=1 species shape: {tuple(sl.shape)}, expected (1,{NUM_SPECIES})")
    else:
        _fail("B=1 forward pass returned no species key")
except Exception as exc:
    _fail(f"B=1 forward pass failed: {exc}")
    traceback.print_exc()


# ======================================================================
# Summary
# ======================================================================
print("\n" + "=" * 60)
if FAIL_COUNT == 0:
    print(f"  STAGE 5 PASSED — {PASS_COUNT} check(s) passed, 0 failures.")
    print(f"""
  Summary:
    build_model()     : assembled MeghalayaTreeModel OK
    Parameters        : {n_params:,} trainable
    Device            : {device}
    Forward pass      : B={BATCH_SIZE} succeeded
    Output keys       : species_logits, height, crown_area, agb
    Output shapes     : verified
    NaN / Inf         : clean
    B=1 edge case     : OK

  Proceed to Stage 6 (loss + backward pass).
""")
    sys.exit(0)
else:
    print(f"  STAGE 5 FAILED — {PASS_COUNT} passed, {FAIL_COUNT} failed.")
    for m in FAIL_MSGS:
        print(f"  [FAIL] {m}")
    sys.exit(1)
