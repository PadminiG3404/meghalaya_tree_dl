"""
stage9_evaluate.py
==================
Stage 9: Evaluate best checkpoint on the held-out test split.

Loads checkpoints/best_model.pt, runs inference on data/processed/test.h5,
and reports full classification + regression metrics.
Results saved to logs/eval_results.json.

Gates
-----
9A  best_model.pt checkpoint loads cleanly
9B  Inference over test set completes (50 samples, no crash)
9C  All metric values are finite (no NaN/Inf)
9D  OA >= 0 and F1-macro >= 0 (valid range)
9E  MAE for height / crown_area / AGB are finite
9F  eval_results.json written to logs/

Usage
-----
    cd F:/Padmini Works/Projects/New Project/meghalaya_tree_dl
    python scripts/stage9_evaluate.py
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from configs import load_config
from data.hdf5_dataset import MeghalayaHDF5Dataset
from main import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stage9")

CONFIG_PATH = ROOT / "configs" / "config.yaml"
TEST_H5     = ROOT / "data"   / "processed" / "test.h5"
CKPT_PATH   = ROOT / "checkpoints" / "best_model.pt"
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
    print("STAGE 9 — Test Set Evaluation")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    cfg = load_config(str(CONFIG_PATH))

    # ------------------------------------------------------------------
    print("\n--- 9A: Load checkpoint ---")
    # ------------------------------------------------------------------
    if not CKPT_PATH.exists():
        chk("9A: best_model.pt exists", False, str(CKPT_PATH))
        _summary()
        return
    chk("9A: best_model.pt exists", True, str(CKPT_PATH))

    model = build_model(cfg).to(device)
    try:
        state = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        model.eval()
        ep  = state.get("epoch", "?")
        vf  = state.get("val_f1", "?")
        chk("9A: Checkpoint state_dict loaded",
            True, f"epoch={ep}  val_f1={vf}")
        log.info("Checkpoint: epoch=%s  val_f1=%s", ep, vf)
    except Exception as exc:
        chk("9A: Checkpoint state_dict loaded", False, str(exc))
        _summary()
        return

    # ------------------------------------------------------------------
    print("\n--- 9B: Inference on test split ---")
    # ------------------------------------------------------------------
    test_ds = MeghalayaHDF5Dataset(TEST_H5, augment=False)
    log.info("Test samples: %d", len(test_ds))
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    all_sp_pred: list[np.ndarray] = []
    all_sp_true: list[np.ndarray] = []
    all_ht_pred: list[np.ndarray] = []
    all_ht_true: list[np.ndarray] = []
    all_cr_pred: list[np.ndarray] = []
    all_cr_true: list[np.ndarray] = []
    all_ag_pred: list[np.ndarray] = []
    all_ag_true: list[np.ndarray] = []

    try:
        with torch.no_grad():
            for batch in test_loader:
                batch = {
                    k: v.to(device, non_blocking=True)
                    if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                preds = model(batch)

                all_sp_pred.append(preds["species"].argmax(1).cpu().numpy())
                all_sp_true.append(batch["species_label"].long().cpu().numpy())

                all_ht_pred.append(preds["height"].squeeze(1).cpu().numpy())
                all_ht_true.append(batch["height"].float().cpu().numpy())

                all_cr_pred.append(preds["crown"].squeeze(1).cpu().numpy())
                all_cr_true.append(batch["crown_area"].float().cpu().numpy())

                all_ag_pred.append(preds["agb"].squeeze(1).cpu().numpy())
                all_ag_true.append(batch["agb"].float().cpu().numpy())

        n_samples = sum(len(a) for a in all_sp_pred)
        chk("9B: Inference completed", True, f"{n_samples} test samples processed")
    except Exception as exc:
        chk("9B: Inference completed", False, str(exc))
        _summary()
        return

    # ------------------------------------------------------------------
    print("\n--- 9C-9F: Compute metrics ---")
    # ------------------------------------------------------------------
    results: dict[str, float] = {}

    # Classification
    y_pred = np.concatenate(all_sp_pred)
    y_true = np.concatenate(all_sp_true)

    from sklearn.metrics import (
        accuracy_score, cohen_kappa_score,
        f1_score, classification_report,
    )
    oa          = float(accuracy_score(y_true, y_pred))
    f1_macro    = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    kappa       = float(cohen_kappa_score(y_true, y_pred))

    results.update({
        "oa": oa, "f1_macro": f1_macro,
        "f1_weighted": f1_weighted, "kappa": kappa,
    })

    log.info(
        "Classification — OA=%.4f  F1-macro=%.4f  F1-weighted=%.4f  Kappa=%.4f",
        oa, f1_macro, f1_weighted, kappa,
    )
    print(f"\n  Per-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    # Regression helpers
    def _reg(preds, trues, prefix):
        p = np.concatenate(preds)
        t = np.concatenate(trues)
        mae  = float(np.mean(np.abs(p - t)))
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        ss_res = np.sum((t - p) ** 2)
        ss_tot = np.sum((t - t.mean()) ** 2)
        r2 = float(1.0 - ss_res / (ss_tot + 1e-9))
        log.info("%s — MAE=%.4f  RMSE=%.4f  R²=%.4f", prefix, mae, rmse, r2)
        return {f"{prefix}_mae": mae, f"{prefix}_rmse": rmse, f"{prefix}_r2": r2}

    results.update(_reg(all_ht_pred, all_ht_true, "height"))
    results.update(_reg(all_cr_pred, all_cr_true, "crown_area"))
    results.update(_reg(all_ag_pred, all_ag_true, "agb"))

    m_finite = all(math.isfinite(v) for v in results.values())
    chk("9C: All metric values finite", m_finite,
        f"{sum(math.isfinite(v) for v in results.values())}/{len(results)} finite")

    chk("9D: OA in [0,1]",  0.0 <= oa  <= 1.0, f"oa={oa:.4f}")
    chk("9D: F1-macro in [0,1]", 0.0 <= f1_macro <= 1.0, f"f1={f1_macro:.4f}")

    ht_mae = results.get("height_mae", float("nan"))
    cr_mae = results.get("crown_area_mae", float("nan"))
    ag_mae = results.get("agb_mae", float("nan"))
    chk("9E: Height MAE finite", math.isfinite(ht_mae), f"mae={ht_mae:.4f}")
    chk("9E: Crown MAE finite",  math.isfinite(cr_mae), f"mae={cr_mae:.4f}")
    chk("9E: AGB MAE finite",    math.isfinite(ag_mae), f"mae={ag_mae:.4f}")

    # 9F: save JSON
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOG_DIR / "eval_results.json"
    try:
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        chk("9F: eval_results.json saved", True, str(out_path))
    except Exception as exc:
        chk("9F: eval_results.json saved", False, str(exc))

    # Print summary table
    print(f"\n  ╔══════════════════════════════════════╗")
    print(f"  ║         TEST EVALUATION SUMMARY      ║")
    print(f"  ╠══════════════════════════════════════╣")
    print(f"  ║  OA            = {oa:.4f}               ║")
    print(f"  ║  F1-macro      = {f1_macro:.4f}               ║")
    print(f"  ║  F1-weighted   = {f1_weighted:.4f}               ║")
    print(f"  ║  Kappa         = {kappa:.4f}               ║")
    print(f"  ╠══════════════════════════════════════╣")
    print(f"  ║  Height MAE    = {ht_mae:.4f}               ║")
    print(f"  ║  Crown MAE     = {cr_mae:.4f}               ║")
    print(f"  ║  AGB MAE       = {ag_mae:.4f}               ║")
    print(f"  ╚══════════════════════════════════════╝")

    _summary()


def _summary() -> None:
    global CHECKS_TOTAL, CHECKS_PASS
    print()
    bar = "=" * 70
    print(bar)
    if CHECKS_PASS == CHECKS_TOTAL:
        print(f"  STAGE 9 PASSED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    else:
        print(f"  STAGE 9 FAILED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    print(bar)


if __name__ == "__main__":
    main()
