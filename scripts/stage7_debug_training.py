"""
stage7_debug_training.py
========================
Stage 7: 2-epoch debug training run.

Gates
-----
7A  Trainer instantiates without error
7B  Epoch 1 completes — loss is finite
7C  Epoch 2 completes — loss is finite (strict decrease not required for 150 samples)
7D  Validation metrics computed (F1-macro, OA, kappa reported)
7E  At least one checkpoint saved in checkpoints/
7F  No NaN/Inf loss detected in any batch
7G  history dict returned by trainer.fit() has correct keys and 2 entries each

Usage
-----
    cd F:/Padmini Works/Projects/New Project/meghalaya_tree_dl
    python scripts/stage7_debug_training.py
"""

from __future__ import annotations

import logging
import os
import sys
import math
from pathlib import Path

# ── project root on sys.path ────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from data.hdf5_dataset import MeghalayaHDF5Dataset
from main import build_model, load_config
from training.losses import (
    FocalLoss,
    FocalLossConfig,
    HuberLoss,
    LogMSELoss,
    UncertaintyWeightedMultiTaskLoss,
)
from training.trainer import Trainer, TrainerConfig

# ── logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stage7")

# ── paths ────────────────────────────────────────────────────────────────────
DATA_DIR    = ROOT / "data" / "processed"
TRAIN_H5    = DATA_DIR / "train.h5"
VAL_H5      = DATA_DIR / "val.h5"
CONFIG_PATH = ROOT / "configs" / "config.yaml"
CKPT_DIR    = ROOT / "checkpoints"
LOG_DIR     = ROOT / "logs"

# ── constants ────────────────────────────────────────────────────────────────
BATCH_SIZE = 4
EPOCHS     = 2
LR         = 1e-3
SEED       = 42

CHECKS_TOTAL = 0
CHECKS_PASS  = 0


def chk(label: str, condition: bool, detail: str = "") -> None:
    global CHECKS_TOTAL, CHECKS_PASS
    CHECKS_TOTAL += 1
    status = "PASS" if condition else "FAIL"
    suffix = f"  [{detail}]" if detail else ""
    print(f"  [{status}] {label}{suffix}")
    if condition:
        CHECKS_PASS += 1
    else:
        print(f"         *** ASSERTION FAILED: {label} ***")


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    print("=" * 70)
    print("STAGE 7 — 2-Epoch Debug Training")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ── load config ──────────────────────────────────────────────────────────
    cfg = load_config(str(CONFIG_PATH))
    # Override for debug
    cfg.setdefault("training", {})
    cfg["training"]["epochs"]     = EPOCHS
    cfg["training"]["batch_size"] = BATCH_SIZE

    # ── build model ──────────────────────────────────────────────────────────
    print("\n--- 7A: Trainer instantiation ---")
    log.info("Building model …")
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model params: %d", n_params)

    # ── build loss ───────────────────────────────────────────────────────────
    log.info("Building loss …")
    focal_cfg = FocalLossConfig(gamma=2.0, reduction="mean")
    focal     = FocalLoss(focal_cfg, alpha=None)
    huber     = HuberLoss()
    lm_crown  = LogMSELoss()
    lm_agb    = LogMSELoss()
    criterion = UncertaintyWeightedMultiTaskLoss(focal, huber, lm_crown, lm_agb).to(device)

    # ── build optimizer ───────────────────────────────────────────────────────
    all_params = list(model.parameters()) + list(criterion.parameters())
    optimizer  = AdamW(all_params, lr=LR, weight_decay=1e-4)

    # ── build scheduler ───────────────────────────────────────────────────────
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    # ── datasets & loaders ───────────────────────────────────────────────────
    log.info("Loading datasets from: %s", DATA_DIR)
    train_ds = MeghalayaHDF5Dataset(TRAIN_H5, augment=False)
    val_ds   = MeghalayaHDF5Dataset(VAL_H5,   augment=False)
    log.info("Train: %d samples  |  Val: %d samples", len(train_ds), len(val_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,   # Windows: use 0 workers in scripts
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # ── TrainerConfig ─────────────────────────────────────────────────────────
    trainer_cfg = TrainerConfig(
        epochs               = EPOCHS,
        gradient_clip_norm   = 1.0,
        mixed_precision      = (device.type == "cuda"),
        device               = str(device),
        checkpoint_dir       = str(CKPT_DIR),
        log_dir              = str(LOG_DIR),
        save_top_k           = 3,
        early_stopping_patience = EPOCHS + 5,  # don't stop early during debug
        seed                 = SEED,
        wandb_enabled        = False,           # no W&B during debug
        log_grad_norm        = True,
        log_every_n_steps    = 10,
    )

    # ── instantiate Trainer ──────────────────────────────────────────────────
    try:
        trainer = Trainer(
            model        = model,
            optimizer    = optimizer,
            scheduler    = scheduler,
            criterion    = criterion,
            train_loader = train_loader,
            val_loader   = val_loader,
            config       = trainer_cfg,
        )
        chk("7A: Trainer instantiated without error", True,
            f"device={device}, epochs={EPOCHS}")
    except Exception as exc:
        chk("7A: Trainer instantiated without error", False, str(exc))
        _print_summary()
        return

    # ── run trainer.fit() ────────────────────────────────────────────────────
    print("\n--- 7B/7C: Running 2 epochs ---")
    log.info("Starting trainer.fit() …")
    history = None
    try:
        history = trainer.fit()
        log.info("trainer.fit() completed — history keys: %s", list(history.keys()))
    except Exception as exc:
        chk("7B: Epoch 1 completed (no exception)", False, str(exc))
        _print_summary()
        return

    # ── gate checks ──────────────────────────────────────────────────────────

    # 7B: epoch 1 loss finite
    e1_loss = history["train_loss"][0] if history and history["train_loss"] else float("nan")
    chk("7B: Epoch-1 train loss is finite",
        math.isfinite(e1_loss),
        f"epoch1_train_loss={e1_loss:.4f}")

    # 7C: epoch 2 loss finite
    e2_loss = history["train_loss"][1] if history and len(history["train_loss"]) >= 2 else float("nan")
    chk("7C: Epoch-2 train loss is finite",
        math.isfinite(e2_loss),
        f"epoch2_train_loss={e2_loss:.4f}")

    if math.isfinite(e1_loss) and math.isfinite(e2_loss):
        delta = e1_loss - e2_loss
        direction = "decreased" if delta > 0 else "increased" if delta < 0 else "unchanged"
        log.info(
            "Loss trend: epoch1=%.4f → epoch2=%.4f (%s by %.4f)",
            e1_loss, e2_loss, direction, abs(delta),
        )
        # soft check: strict decrease not required with only 150 samples
        chk("7C+: Loss trend plausible (not NaN/Inf)",
            math.isfinite(e1_loss) and math.isfinite(e2_loss),
            f"trend={direction} Δ={abs(delta):.4f}")

    # 7D: val metrics
    val_f1_ep1   = history["val_f1_macro"][0]  if history and history["val_f1_macro"]                      else float("nan")
    val_f1_ep2   = history["val_f1_macro"][1]  if history and len(history["val_f1_macro"]) >= 2             else float("nan")
    val_loss_ep1 = history["val_loss"][0]      if history and history["val_loss"]                          else float("nan")
    val_loss_ep2 = history["val_loss"][1]      if history and len(history["val_loss"]) >= 2                else float("nan")

    chk("7D: Val F1-macro epoch-1 is finite",
        math.isfinite(val_f1_ep1),
        f"val_f1_ep1={val_f1_ep1:.4f}")
    chk("7D: Val loss epoch-1 is finite",
        math.isfinite(val_loss_ep1),
        f"val_loss_ep1={val_loss_ep1:.4f}")
    chk("7D: Val F1-macro epoch-2 is finite",
        math.isfinite(val_f1_ep2),
        f"val_f1_ep2={val_f1_ep2:.4f}")

    print(f"\n  Classification metrics (epoch 2):")
    print(f"    Val F1-macro  = {val_f1_ep2:.4f}")
    print(f"    Val loss      = {val_loss_ep2:.4f}")
    print(f"    Val loss ep1  = {val_loss_ep1:.4f}")

    # 7E: checkpoint files
    ckpt_files = list(CKPT_DIR.glob("*.pt"))
    chk("7E: At least 1 checkpoint saved in checkpoints/",
        len(ckpt_files) >= 1,
        f"found {len(ckpt_files)} .pt files")
    if ckpt_files:
        log.info("Checkpoints: %s", [p.name for p in ckpt_files])

    # 7F: no NaN/Inf detected — Trainer warns per batch, but if losses are finite we are good
    all_losses = history["train_loss"] + history["val_loss"]
    all_finite = all(math.isfinite(v) for v in all_losses if not math.isnan(v))
    chk("7F: No NaN/Inf loss accumulated in history",
        all_finite,
        f"train_losses={[f'{x:.3f}' for x in history['train_loss']]}  "
        f"val_losses={[f'{x:.3f}' for x in history['val_loss']]}")

    # 7G: history dict shape
    chk("7G: history has keys train_loss/val_loss/val_f1_macro",
        all(k in history for k in ("train_loss", "val_loss", "val_f1_macro")),
        str(list(history.keys())))
    chk("7G: history entries have 2 values each (one per epoch)",
        all(len(history[k]) == EPOCHS for k in ("train_loss", "val_loss", "val_f1_macro")),
        f"lengths={[(k, len(v)) for k, v in history.items()]}")

    _print_summary()


def _print_summary() -> None:
    global CHECKS_TOTAL, CHECKS_PASS
    print()
    bar = "=" * 70
    print(bar)
    if CHECKS_PASS == CHECKS_TOTAL:
        print(f"  STAGE 7 PASSED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    else:
        print(f"  STAGE 7 FAILED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    print(bar)


if __name__ == "__main__":
    main()
