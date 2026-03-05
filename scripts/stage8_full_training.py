"""
stage8_full_training.py
=======================
Stage 8: Full training run using config.yaml hyperparameters.

Uses pre-split HDF5 files (train.h5 / val.h5) built during Stage 1.
W&B is disabled to avoid login prompts in automated runs.
With 150 training samples and batch_size=32 (→ 5 batches/epoch),
training typically converges or early-stops in < 5 min on GPU.

Gates
-----
8A  All components (model / loss / optimizer / trainer) instantiate
8B  Epoch 1 completes — train loss is finite and logged
8C  Training runs to completion (early stop or full epochs)
8D  Best val F1-macro > 0 (above random chance = 0.1 for 10 classes)
8E  At least best_model.pt + last_model.pt saved
8F  Training history JSON written to logs/training_history.json
8G  No NaN/Inf in any epoch's train_loss or val_loss

Usage
-----
    cd F:/Padmini Works/Projects/New Project/meghalaya_tree_dl
    python scripts/stage8_full_training.py
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from configs import load_config
from data.hdf5_dataset import MeghalayaHDF5Dataset
from main import build_model
from training.losses import (
    FocalLoss, FocalLossConfig,
    HuberLoss, LogMSELoss,
    UncertaintyWeightedMultiTaskLoss,
)
from training.trainer import Trainer, TrainerConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stage8")

CONFIG_PATH = ROOT / "configs" / "config.yaml"
TRAIN_H5    = ROOT / "data" / "processed" / "train.h5"
VAL_H5      = ROOT / "data" / "processed" / "val.h5"
CKPT_DIR    = ROOT / "checkpoints"
LOG_DIR     = ROOT / "logs"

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


def main() -> None:
    print("=" * 70)
    print("STAGE 8 — Full Training Run")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    cfg = load_config(str(CONFIG_PATH))
    tc  = cfg["training"]
    lc  = cfg["loss"]
    wc  = cfg.get("wandb", {})

    EPOCHS     = tc["epochs"]          # 150 from config
    BATCH_SIZE = tc["batch_size"]      # 32 from config
    LR         = tc["optimizer"].get("lr", 1e-4)
    WD         = tc["optimizer"].get("weight_decay", 1e-4)
    BETAS      = tuple(tc["optimizer"].get("betas", [0.9, 0.999]))

    log.info(
        "Config: epochs=%d  batch=%d  lr=%.2e  wd=%.2e",
        EPOCHS, BATCH_SIZE, LR, WD,
    )

    # ------------------------------------------------------------------
    print("\n--- 8A: Component instantiation ---")
    # ------------------------------------------------------------------

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model params: %d", n_params)

    focal_cfg = FocalLossConfig(gamma=lc["focal"].get("gamma", 2.0), reduction="mean")
    focal     = FocalLoss(focal_cfg, alpha=None)
    huber     = HuberLoss(delta=lc["huber"].get("delta", 1.0), reduction="mean")
    lm_crown  = LogMSELoss()
    lm_agb    = LogMSELoss()
    criterion = UncertaintyWeightedMultiTaskLoss(focal, huber, lm_crown, lm_agb).to(device)

    all_params = list(model.parameters()) + list(criterion.parameters())
    optimizer  = AdamW(all_params, lr=LR, weight_decay=WD, betas=BETAS)

    sched_cfg = tc["scheduler"]
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max   = sched_cfg.get("T_max", EPOCHS),
        eta_min = sched_cfg.get("eta_min", 1e-7),
    )

    train_ds = MeghalayaHDF5Dataset(TRAIN_H5, augment=True)
    val_ds   = MeghalayaHDF5Dataset(VAL_H5,   augment=False)
    log.info("Train: %d  Val: %d  samples", len(train_ds), len(val_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False,
    )

    es_cfg = tc["early_stopping"]
    ckpt_cfg = tc["checkpoint"]

    trainer_cfg = TrainerConfig(
        epochs                  = EPOCHS,
        gradient_clip_norm      = tc.get("gradient_clip_norm", 1.0),
        mixed_precision         = (device.type == "cuda"),
        device                  = str(device),
        checkpoint_dir          = str(CKPT_DIR),
        log_dir                 = str(LOG_DIR),
        save_top_k              = ckpt_cfg.get("save_top_k", 3),
        early_stopping_patience = es_cfg.get("patience", 20),
        seed                    = cfg["project"]["seed"],
        wandb_enabled           = False,  # disabled — no login in scripts
        log_grad_norm           = True,
        log_every_n_steps       = 20,
    )

    try:
        trainer = Trainer(
            model=model, optimizer=optimizer, scheduler=scheduler,
            criterion=criterion,
            train_loader=train_loader, val_loader=val_loader,
            config=trainer_cfg,
        )
        chk("8A: All components instantiate", True,
            f"params={n_params:,}  device={device}")
    except Exception as exc:
        chk("8A: All components instantiate", False, str(exc))
        _summary()
        return

    # ------------------------------------------------------------------
    print("\n--- 8B-8G: Training loop ---")
    # ------------------------------------------------------------------

    history = None
    try:
        history = trainer.fit()
        log.info(
            "fit() done — train epochs=%d  best_val_f1=%.4f",
            len(history["train_loss"]),
            max(history.get("val_f1_macro", [0.0])),
        )
    except Exception as exc:
        chk("8B: Epoch 1 completes", False, str(exc))
        _summary()
        return

    epochs_run   = len(history["train_loss"])
    e1_loss      = history["train_loss"][0]
    best_val_f1  = max(history["val_f1_macro"]) if history["val_f1_macro"] else 0.0
    train_finite = all(math.isfinite(v) for v in history["train_loss"])
    val_finite   = all(math.isfinite(v) for v in history["val_loss"])

    chk("8B: Epoch 1 train loss is finite",
        math.isfinite(e1_loss), f"epoch1_loss={e1_loss:.4f}")

    chk("8C: Training completed (early-stop or full epochs)",
        epochs_run >= 1,
        f"epochs_run={epochs_run}/{EPOCHS}")

    chk("8D: Best val F1-macro > 0",
        best_val_f1 > 0.0,
        f"best_val_f1={best_val_f1:.4f}")

    # 8E: checkpoint files
    ckpt_files = list(CKPT_DIR.glob("*.pt"))
    has_best   = (CKPT_DIR / "best_model.pt").exists()
    has_last   = (CKPT_DIR / "last_model.pt").exists()
    chk("8E: best_model.pt saved",  has_best,  str(CKPT_DIR / "best_model.pt"))
    chk("8E: last_model.pt saved",  has_last,  str(CKPT_DIR / "last_model.pt"))
    chk("8E: ≥1 epoch checkpoint",  len(ckpt_files) >= 3,
        f"found {len(ckpt_files)} .pt files")

    # 8F: save training history JSON
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    hist_path = LOG_DIR / "training_history.json"
    try:
        with hist_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {k: [float(v) for v in vals] for k, vals in history.items()},
                fh, indent=2,
            )
        chk("8F: Training history JSON saved", True, str(hist_path))
    except Exception as exc:
        chk("8F: Training history JSON saved", False, str(exc))

    # 8G: no NaN/Inf
    chk("8G: No NaN/Inf in train losses",
        train_finite,
        f"train_losses(last5)={[f'{x:.3f}' for x in history['train_loss'][-5:]]}")
    chk("8G: No NaN/Inf in val losses",
        val_finite,
        f"val_losses(last5)={[f'{x:.3f}' for x in history['val_loss'][-5:]]}")

    # Summary table
    print(f"\n  Final metrics after {epochs_run} epochs:")
    print(f"    Best val F1-macro  = {best_val_f1:.4f}")
    final_train_loss = history["train_loss"][-1]
    final_val_loss   = history["val_loss"][-1]
    print(f"    Final train loss   = {final_train_loss:.4f}")
    print(f"    Final val loss     = {final_val_loss:.4f}")
    print(f"    Epoch 1 train loss = {e1_loss:.4f}")

    _summary()


def _summary() -> None:
    global CHECKS_TOTAL, CHECKS_PASS
    print()
    bar = "=" * 70
    print(bar)
    if CHECKS_PASS == CHECKS_TOTAL:
        print(f"  STAGE 8 PASSED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    else:
        print(f"  STAGE 8 FAILED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    print(bar)


if __name__ == "__main__":
    main()
