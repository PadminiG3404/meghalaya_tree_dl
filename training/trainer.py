"""
trainer.py
==========
Full research-grade training engine for the multimodal multi-task tree
species identification pipeline.

Responsibilities
----------------
- Seed management (Python / NumPy / PyTorch) for deterministic training
- Mixed precision (torch.cuda.amp) forward and backward passes via GradScaler
- Gradient clipping with configurable max L2 norm
- Cosine annealing LR scheduler step per epoch
- Per-epoch train / validation loops with structured metric dicts
- Early stopping on validation F1-macro (patience configurable)
- Best-checkpoint saving (top-K by val F1-macro) + persistent last_model.pt
- Configurable W&B logging hooks (metrics, grad norms, LR)
- Graceful crash handling: emergency checkpoint on uncaught exception
- NaN/Inf loss detection with warning + safe abort

Design constraints
------------------
- No global state; all configuration via constructor
- train_step and val_step cleanly separated
- Explicit device management throughout
- Logs structured dicts — compatible with W&B, TensorBoard, CSV
"""

from __future__ import annotations

import heapq
import logging
import math
import os
import random
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors or dicts of tensors to *device*."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = [_to_device(v, device) for v in obj]
        return type(obj)(moved)
    return obj


def _grad_norm(model: nn.Module) -> float:
    """Compute the global L2 norm of all parameter gradients."""
    total_sq: float = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().data.norm(2).item() ** 2
    return math.sqrt(total_sq)


def _safe_sklearn_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute F1-macro, overall accuracy (OA), and Cohen's kappa.

    Falls back to zeros if sklearn is unavailable or inputs are degenerate.
    """
    try:
        from sklearn.metrics import (  # type: ignore[import]
            accuracy_score,
            cohen_kappa_score,
            f1_score,
        )
    except ImportError:
        warnings.warn(
            "scikit-learn not found — classification metrics will be 0.0.",
            ImportWarning,
            stacklevel=2,
        )
        return {"f1_macro": 0.0, "oa": 0.0, "kappa": 0.0}

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {"f1_macro": 0.0, "oa": 0.0, "kappa": 0.0}

    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "oa":       float(accuracy_score(y_true, y_pred)),
        "kappa":    float(cohen_kappa_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainerConfig:
    """Runtime configuration for the Trainer.

    Attributes
    ----------
    epochs:
        Maximum number of training epochs.
    gradient_clip_norm:
        Max L2 norm for gradient clipping. Applied each optimiser step.
        Set ≤ 0 to disable clipping.
    mixed_precision:
        Enable ``torch.cuda.amp`` automatic mixed precision.
    device:
        Training device string (``"cuda"``, ``"cuda:0"``, ``"cpu"``).
    checkpoint_dir:
        Directory to save model checkpoints.
    log_dir:
        Directory for text / TensorBoard event logs.
    save_top_k:
        Number of best epoch checkpoints to retain (ranked by val F1-macro).
    early_stopping_patience:
        Epochs without val F1-macro improvement before halting.
    seed:
        Global reproducibility seed (Python / NumPy / PyTorch / cuDNN).
    wandb_enabled:
        Whether to upload metrics to Weights & Biases.
    wandb_project:
        W&B project name.
    wandb_entity:
        W&B entity (team or user handle). ``None`` → W&B default.
    log_grad_norm:
        If True, compute and log gradient L2 norm every step.
    log_every_n_steps:
        Step interval for per-step console / W&B logging.
    """

    epochs: int = 150
    gradient_clip_norm: float = 1.0
    mixed_precision: bool = True
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    save_top_k: int = 3
    early_stopping_patience: int = 20
    seed: int = 42
    wandb_enabled: bool = True
    wandb_project: str = "meghalaya-tree-dl"
    wandb_entity: Optional[str] = None
    log_grad_norm: bool = True
    log_every_n_steps: int = 50

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}.")
        if self.gradient_clip_norm < 0:
            raise ValueError(
                f"gradient_clip_norm must be ≥ 0 (0 = disabled), "
                f"got {self.gradient_clip_norm}."
            )
        if self.save_top_k < 1:
            raise ValueError(f"save_top_k must be ≥ 1, got {self.save_top_k}.")
        if self.early_stopping_patience < 1:
            raise ValueError(
                f"early_stopping_patience must be ≥ 1, "
                f"got {self.early_stopping_patience}."
            )


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Patience-based early stopping monitor.

    Parameters
    ----------
    patience:
        Number of epochs to wait after the last improvement before
        returning ``True`` from :meth:`step`.
    mode:
        ``"max"`` for metrics where *higher is better* (e.g. F1-macro),
        ``"min"`` for loss-based monitoring.
    min_delta:
        Minimum absolute change in the monitored value to qualify as an
        improvement.  Prevents stopping premature on noise.
    """

    def __init__(
        self,
        patience: int,
        mode: str = "max",
        min_delta: float = 1e-4,
    ) -> None:
        if mode not in {"max", "min"}:
            raise ValueError(f"mode must be 'max' or 'min', got '{mode}'.")
        if patience < 1:
            raise ValueError(f"patience must be ≥ 1, got {patience}.")

        self.patience   = patience
        self.mode       = mode
        self.min_delta  = abs(min_delta)
        self._counter   = 0
        self._best: float = -math.inf if mode == "max" else math.inf

    # ------------------------------------------------------------------
    def step(self, value: float) -> bool:
        """Update monitor with the latest metric value.

        Parameters
        ----------
        value:
            Current epoch's monitored metric value.

        Returns
        -------
        bool
            ``True`` if training should stop (patience exhausted),
            ``False`` otherwise.
        """
        if self._is_improvement(value):
            self._best   = value
            self._counter = 0
            log.debug("EarlyStopping: new best = %.6f", value)
            return False

        self._counter += 1
        log.debug(
            "EarlyStopping: no improvement (%.6f vs best %.6f), "
            "counter %d / %d",
            value, self._best, self._counter, self.patience,
        )
        return self._counter >= self.patience

    # ------------------------------------------------------------------
    def _is_improvement(self, value: float) -> bool:
        if self.mode == "max":
            return value > self._best + self.min_delta
        return value < self._best - self.min_delta

    # ------------------------------------------------------------------
    @property
    def best_value(self) -> float:
        """Best monitored value observed so far."""
        return self._best

    @property
    def counter(self) -> int:
        """Number of epochs since the last improvement."""
        return self._counter


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Full training loop orchestrator for the multi-task geospatial model.

    Parameters
    ----------
    model:
        The assembled multi-modal, multi-task ``nn.Module``.
    optimizer:
        Configured optimiser (AdamW recommended).
    scheduler:
        LR scheduler (CosineAnnealingLR recommended).
        ``scheduler.step()`` is called **once per epoch**, after validation.
    criterion:
        Loss callable — must return ``(total_loss, components_dict)``
        in the style of :class:`training.losses.UncertaintyWeightedMultiTaskLoss`.
        ``components_dict`` must contain at minimum:
        ``"total"``, ``"species"``, ``"height"``, ``"crown"``, ``"agb"``.
    train_loader:
        DataLoader for the spatially-split training partition.
        Batches must contain a dict with at minimum:
        ``"hs_patch"``, ``"lidar_voxel"``, ``"species_label"``,
        ``"height"``, ``"crown_area"``, ``"agb"``.
    val_loader:
        DataLoader for the spatially-split validation partition.
    config:
        :class:`TrainerConfig` instance.

    Raises
    ------
    RuntimeError
        If ``config.device`` requests CUDA but no GPU is available.

    Examples
    --------
    ::

        cfg     = TrainerConfig(epochs=100, device="cuda")
        trainer = Trainer(model, opt, scheduler, criterion,
                          train_loader, val_loader, cfg)
        history = trainer.fit()
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainerConfig,
    ) -> None:
        # ---- device resolution ----------------------------------------
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"config.device='{config.device}' requested but CUDA is not "
                "available on this machine.  Set config.device='cpu'."
            )
        self.device = torch.device(config.device)

        # ---- core components ------------------------------------------
        self.model        = model.to(self.device)
        self.optimizer    = optimizer
        self.scheduler    = scheduler
        self.criterion    = criterion
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.config       = config

        # ---- reproducibility ------------------------------------------
        self._set_seed(config.seed)

        # ---- AMP GradScaler ------------------------------------------
        # GradScaler is a no-op on CPU; use only when CUDA available
        _use_amp = (
            config.mixed_precision
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        )
        self._amp_enabled: bool = _use_amp
        self._scaler = torch.cuda.amp.GradScaler(enabled=_use_amp)

        # ---- directories ---------------------------------------------
        self._ckpt_dir  = Path(config.checkpoint_dir)
        self._log_dir   = Path(config.log_dir)
        self._ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._log_dir.mkdir(parents=True, exist_ok=True)

        # ---- early stopping ------------------------------------------
        self._early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            mode="max",       # monitor val F1-macro (higher is better)
            min_delta=1e-4,
        )

        # ---- checkpoint bookkeeping - min-heap of (val_f1, path) ------
        # heap stores (-val_f1, path_str) so that heappop gives the WORST
        self._top_k_heap: list[tuple[float, str]] = []  # (-f1, path)

        # ---- W&B ------------------------------------------------------
        self._wandb: Any = None
        self._wandb_run: Any = None
        if config.wandb_enabled:
            self._init_wandb()

        # ---- training state ------------------------------------------
        self._global_step = 0
        self._history: dict[str, list[float]] = {
            "train_loss":   [],
            "val_loss":     [],
            "val_f1_macro": [],
        }

        log.info(
            "Trainer initialised — device=%s  AMP=%s  epochs=%d  "
            "patience=%d  clip_norm=%.2f",
            self.device, self._amp_enabled,
            config.epochs, config.early_stopping_patience,
            config.gradient_clip_norm,
        )

    def _init_wandb(self) -> None:
        """Initialise W&B run; silently fall back if wandb not installed."""
        try:
            import wandb as _wandb  # type: ignore[import]
            self._wandb = _wandb
            self._wandb_run = _wandb.init(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                config=self.config.__dict__,
                reinit=True,
            )
            log.info("W&B run initialised: %s", self._wandb_run.url)
        except ImportError:
            warnings.warn(
                "wandb not installed — W&B logging disabled. "
                "Install via: pip install wandb",
                ImportWarning,
                stacklevel=2,
            )
            self.config.wandb_enabled = False
        except Exception as exc:
            warnings.warn(
                f"W&B initialisation failed ({exc}) — W&B logging disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.config.wandb_enabled = False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self) -> dict[str, list[float]]:
        """Execute the full training loop.

        Returns
        -------
        dict[str, list[float]]
            Training history; keys ``"train_loss"``, ``"val_loss"``,
            ``"val_f1_macro"`` — one float per epoch.

        Raises
        ------
        RuntimeError
            Propagated if a NaN/Inf loss is detected and cannot be
            recovered (after emergency checkpoint save).
        """
        cfg = self.config
        log.info(
            "=== Training start: %d epochs, device=%s ===", cfg.epochs, self.device
        )
        t_start = time.time()

        try:
            for epoch in range(cfg.epochs):
                ep_t0 = time.time()

                # -------- train ----------------------------------------
                train_metrics = self._train_one_epoch(epoch)

                # -------- validate -------------------------------------
                val_metrics = self._validate(epoch)

                # -------- scheduler step (after validation) ------------
                self.scheduler.step()
                current_lr = self._current_lr()

                # -------- history ---------------------------------------
                self._history["train_loss"].append(train_metrics["loss"])
                self._history["val_loss"].append(val_metrics["loss"])
                self._history["val_f1_macro"].append(val_metrics["f1_macro"])

                # -------- checkpoint saving ----------------------------
                self.save_checkpoint(epoch, val_metrics["f1_macro"])

                # -------- save last_model.pt ---------------------------
                self._save_last(epoch)

                # -------- W&B / console log ----------------------------
                combined = {
                    "epoch":    epoch + 1,
                    "lr":       current_lr,
                    **{f"train/{k}": v for k, v in train_metrics.items()},
                    **{f"val/{k}":   v for k, v in val_metrics.items()},
                }
                if cfg.wandb_enabled and self._wandb is not None:
                    self._wandb.log(combined, step=self._global_step)

                ep_elapsed = time.time() - ep_t0
                log.info(
                    "Epoch %d/%d  [%.1fs]  "
                    "train_loss=%.4f  val_loss=%.4f  "
                    "val_f1=%.4f  lr=%.2e",
                    epoch + 1, cfg.epochs, ep_elapsed,
                    train_metrics["loss"], val_metrics["loss"],
                    val_metrics["f1_macro"], current_lr,
                )

                # -------- early stopping --------------------------------
                if self._early_stopping.step(val_metrics["f1_macro"]):
                    log.info(
                        "Early stopping triggered at epoch %d  "
                        "(patience=%d, best_f1=%.4f).",
                        epoch + 1, cfg.early_stopping_patience,
                        self._early_stopping.best_value,
                    )
                    break

        except KeyboardInterrupt:
            log.warning("Training interrupted by user — saving emergency checkpoint.")
            self._emergency_save(epoch if 'epoch' in dir() else -1)

        except Exception as exc:
            log.exception("Unexpected exception during training — saving emergency checkpoint.")
            self._emergency_save(epoch if 'epoch' in dir() else -1)
            raise RuntimeError(
                f"Training aborted at epoch {epoch + 1}: {exc}"
            ) from exc

        finally:
            elapsed = time.time() - t_start
            log.info(
                "=== Training complete in %.1f s — best val_f1=%.4f ===",
                elapsed, self._early_stopping.best_value,
            )
            if cfg.wandb_enabled and self._wandb_run is not None:
                try:
                    self._wandb_run.finish()
                except Exception:
                    pass

        return dict(self._history)

    # ------------------------------------------------------------------
    # Train step
    # ------------------------------------------------------------------

    def _train_one_epoch(self, epoch: int) -> dict[str, float]:
        """Run one training epoch.

        Uses ``torch.cuda.amp.autocast`` when AMP is enabled, clips
        gradients, and accumulates batch metrics.

        Parameters
        ----------
        epoch:
            0-based epoch index.

        Returns
        -------
        dict[str, float]
            Keys: ``"loss"``, ``"cls_loss"``, ``"height_loss"``,
            ``"crown_loss"``, ``"agb_loss"``, ``"grad_norm"``.
        """
        self.model.train()

        accum: dict[str, float] = {
            "loss": 0.0, "cls_loss": 0.0, "height_loss": 0.0,
            "crown_loss": 0.0, "agb_loss": 0.0, "grad_norm": 0.0,
        }
        n_batches = 0
        amp_ctx = (
            torch.cuda.amp.autocast()
            if self._amp_enabled
            else nullcontext()
        )

        for batch_idx, batch in enumerate(self.train_loader):
            batch = _to_device(batch, self.device)

            # ---- extract targets from batch --------------------------
            targets = self._extract_targets(batch)

            # ---- forward pass ----------------------------------------
            self.optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                predictions = self.model(batch)
                total_loss, components = self.criterion(predictions, targets)

            # ---- NaN / Inf guard -------------------------------------
            if not torch.isfinite(total_loss):
                warnings.warn(
                    f"NaN/Inf loss detected at epoch {epoch+1} "
                    f"batch {batch_idx} — skipping batch.",
                    RuntimeWarning,
                    stacklevel=1,
                )
                continue

            # ---- backward + scaler (AMP) + clip ----------------------
            self._scaler.scale(total_loss).backward()

            if self.config.gradient_clip_norm > 0:
                self._scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config.gradient_clip_norm,
                )

            # ---- compute grad norm before scaler step ----------------
            gn = _grad_norm(self.model) if self.config.log_grad_norm else 0.0

            self._scaler.step(self.optimizer)
            self._scaler.update()

            # ---- accumulate metrics ----------------------------------
            detached = {k: float(v) for k, v in components.items()}
            accum["loss"]        += detached.get("total", float(total_loss))
            accum["cls_loss"]    += detached.get("species", 0.0)
            accum["height_loss"] += detached.get("height",  0.0)
            accum["crown_loss"]  += detached.get("crown",   0.0)
            accum["agb_loss"]    += detached.get("agb",     0.0)
            accum["grad_norm"]   += gn
            n_batches += 1
            self._global_step += 1

            # ---- per-step W&B logging --------------------------------
            if (
                self.config.wandb_enabled
                and self._wandb is not None
                and (self._global_step % self.config.log_every_n_steps == 0)
            ):
                step_log: dict[str, float] = {
                    "step/train_loss": detached.get("total", float(total_loss)),
                    "step/lr": self._current_lr(),
                }
                if self.config.log_grad_norm:
                    step_log["step/grad_norm"] = gn
                self._wandb.log(step_log, step=self._global_step)

        if n_batches == 0:
            warnings.warn(
                f"Epoch {epoch+1}: all batches were skipped (NaN/Inf losses).",
                RuntimeWarning,
                stacklevel=1,
            )
            return {k: float("nan") for k in accum}

        return {k: v / n_batches for k, v in accum.items()}

    # ------------------------------------------------------------------
    # Validation step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict[str, float]:
        """Run one validation epoch without gradient computation.

        Collects all predictions, then computes F1-macro, OA, kappa,
        and per-task MAE.

        Parameters
        ----------
        epoch:
            0-based epoch index.

        Returns
        -------
        dict[str, float]
            Keys: ``"loss"``, ``"f1_macro"``, ``"oa"``, ``"kappa"``,
            ``"mae_height"``, ``"mae_crown"``, ``"mae_agb"``.
        """
        self.model.eval()

        total_loss_acc   = 0.0
        n_batches        = 0

        all_species_pred: list[np.ndarray] = []
        all_species_true: list[np.ndarray] = []
        all_height_pred:  list[np.ndarray] = []
        all_height_true:  list[np.ndarray] = []
        all_crown_pred:   list[np.ndarray] = []
        all_crown_true:   list[np.ndarray] = []
        all_agb_pred:     list[np.ndarray] = []
        all_agb_true:     list[np.ndarray] = []

        amp_ctx = (
            torch.cuda.amp.autocast()
            if self._amp_enabled
            else nullcontext()
        )

        for batch in self.val_loader:
            batch   = _to_device(batch, self.device)
            targets = self._extract_targets(batch)

            with amp_ctx:
                predictions = self.model(batch)
                total_loss, components = self.criterion(predictions, targets)

            if torch.isfinite(total_loss):
                total_loss_acc += float(components.get("total", total_loss))
                n_batches += 1

            # ---- classification ----------------------------------------
            if "species" in predictions:
                pred_cls = predictions["species"].argmax(dim=1).cpu().numpy()
                true_cls = targets["species_label"].long().cpu().numpy()
                all_species_pred.append(pred_cls)
                all_species_true.append(true_cls)

            # ---- regression --------------------------------------------
            for task, pred_lst, true_lst in [
                ("height",     all_height_pred,  all_height_true),
                ("crown_area", all_crown_pred,   all_crown_true),
                ("agb",        all_agb_pred,     all_agb_true),
            ]:
                key_pred = task if task in predictions else task.split("_")[0]
                key_tgt  = task
                if key_pred in predictions and key_tgt in targets:
                    pred_lst.append(
                        predictions[key_pred].squeeze(1).cpu().numpy()
                    )
                    true_lst.append(
                        targets[key_tgt].float().cpu().numpy()
                    )

        avg_loss = total_loss_acc / max(n_batches, 1)

        # ---- classification metrics ------------------------------------
        if all_species_pred:
            y_pred = np.concatenate(all_species_pred)
            y_true = np.concatenate(all_species_true)
            cls_metrics = _safe_sklearn_metrics(y_true, y_pred)
        else:
            cls_metrics = {"f1_macro": 0.0, "oa": 0.0, "kappa": 0.0}

        # ---- regression metrics ----------------------------------------
        def _mae(preds: list[np.ndarray], trues: list[np.ndarray]) -> float:
            if not preds:
                return float("nan")
            p = np.concatenate(preds)
            t = np.concatenate(trues)
            return float(np.mean(np.abs(p - t)))

        height_mae = _mae(all_height_pred, all_height_true)
        crown_mae  = _mae(all_crown_pred,  all_crown_true)
        agb_mae    = _mae(all_agb_pred,    all_agb_true)

        return {
            "loss":       avg_loss,
            "f1_macro":   cls_metrics["f1_macro"],
            "oa":         cls_metrics["oa"],
            "kappa":      cls_metrics["kappa"],
            "mae_height": height_mae,
            "mae_crown":  crown_mae,
            "mae_agb":    agb_mae,
        }

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def save_checkpoint(self, epoch: int, val_f1: float) -> None:
        """Persist model state as a dated checkpoint.

        Saves model weights, optimiser, scheduler, scaler, epoch, and
        ``val_f1``.  Maintains a max-heap of the top-K best checkpoints
        and removes the worst when the heap is full.

        Parameters
        ----------
        epoch:
            0-based epoch index.
        val_f1:
            Validation F1-macro at this epoch.
        """
        ckpt_path = self._ckpt_dir / f"epoch_{epoch+1:04d}_f1_{val_f1:.4f}.pt"
        state = {
            "epoch":          epoch,
            "val_f1":         val_f1,
            "model_state":    self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state":   self._scaler.state_dict(),
            "config":         self.config.__dict__,
        }
        torch.save(state, ckpt_path)
        log.info("Checkpoint saved: %s", ckpt_path)

        # ---- top-K management (neg-f1 min-heap) ----------------------
        heapq.heappush(self._top_k_heap, (-val_f1, str(ckpt_path)))
        if len(self._top_k_heap) > self.config.save_top_k:
            _, worst_path = heapq.heappop(self._top_k_heap)
            worst_p = Path(worst_path)
            if worst_p.exists() and worst_p != ckpt_path:
                worst_p.unlink()
                log.debug("Pruned old checkpoint: %s", worst_path)

        # ---- best_model.pt symlink / copy ----------------------------
        is_new_best = (
            not self._top_k_heap
            or (-self._top_k_heap[0][0]) <= val_f1
        )
        if is_new_best or not (self._ckpt_dir / "best_model.pt").exists():
            best_path = self._ckpt_dir / "best_model.pt"
            torch.save(state, best_path)
            log.info(
                "New best model saved (val_f1=%.4f): %s", val_f1, best_path
            )

    def _save_last(self, epoch: int) -> None:
        """Unconditionally overwrite *last_model.pt* with current state."""
        last_path = self._ckpt_dir / "last_model.pt"
        torch.save(
            {
                "epoch":           epoch,
                "model_state":     self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "scaler_state":    self._scaler.state_dict(),
                "config":          self.config.__dict__,
            },
            last_path,
        )

    def _emergency_save(self, epoch: int) -> None:
        """Save current model state to *emergency_checkpoint.pt*."""
        path = self._ckpt_dir / "emergency_checkpoint.pt"
        try:
            torch.save(
                {
                    "epoch":           epoch,
                    "model_state":     self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "config":          self.config.__dict__,
                },
                path,
            )
            log.warning("Emergency checkpoint saved: %s", path)
        except Exception as exc:
            log.error("Failed to save emergency checkpoint: %s", exc)

    def load_checkpoint(self, checkpoint_path: str | Path) -> int:
        """Load model and optimiser states from a checkpoint file.

        Parameters
        ----------
        checkpoint_path:
            Path to the ``.pt`` checkpoint file.

        Returns
        -------
        int
            The epoch number stored in the checkpoint
            (can be used to resume training from this value).

        Raises
        ------
        FileNotFoundError
            If ``checkpoint_path`` does not exist.
        KeyError
            If the checkpoint is missing expected keys.
        """
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {p.resolve()}"
            )

        state = torch.load(p, map_location=self.device)

        self.model.load_state_dict(state["model_state"])
        if "optimizer_state" in state:
            self.optimizer.load_state_dict(state["optimizer_state"])
        if "scheduler_state" in state:
            self.scheduler.load_state_dict(state["scheduler_state"])
        if "scaler_state" in state and self._amp_enabled:
            self._scaler.load_state_dict(state["scaler_state"])

        epoch = int(state.get("epoch", 0))
        val_f1 = float(state.get("val_f1", 0.0))
        log.info(
            "Checkpoint loaded from %s — epoch=%d, val_f1=%.4f",
            p, epoch, val_f1,
        )
        return epoch

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _set_seed(self, seed: int) -> None:
        """Set all random seeds for full determinism.

        Sets seeds for Python ``random``, NumPy, PyTorch (CPU + CUDA),
        and configures cuDNN deterministic mode.

        Parameters
        ----------
        seed:
            Integer seed value.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)   # multi-GPU safety
        torch.backends.cudnn.deterministic = True   # type: ignore[attr-defined]
        torch.backends.cudnn.benchmark     = False  # type: ignore[attr-defined]
        # PYTHONHASHSEED for any hash-based operations
        os.environ["PYTHONHASHSEED"] = str(seed)
        log.debug("Global seed set to %d.", seed)

    @staticmethod
    def _extract_targets(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Extract target tensors from a batch dict.

        Expected batch keys (following HDF5 dataset contract):
        ``"species_label"``, ``"height"``, ``"crown_area"``, ``"agb"``.

        Returns a new dict with keys renamed / shaped to match the loss
        function API (``UncertaintyWeightedMultiTaskLoss``):

        * ``"species_label"``  →  ``"species"``      shape ``(B,)``   int64
        * ``"height"``         →  ``"height"``        shape ``(B, 1)`` float32
        * ``"crown_area"``     →  ``"crown_area"``    shape ``(B, 1)`` float32  (kept for MAE)
        * ``"crown_area"``     →  ``"crown"``         shape ``(B, 1)`` float32  (loss key)
        * ``"agb"``            →  ``"agb"``           shape ``(B, 1)`` float32

        Missing keys are silently omitted so that single-task batches
        are handled gracefully.
        """
        out: dict[str, torch.Tensor] = {}

        # Classification — rename key to match loss function expectation
        if "species_label" in batch:
            out["species"] = batch["species_label"]
            # also keep original key so _validate can access it for metrics
            out["species_label"] = batch["species_label"]

        # Regression — unsqueeze to (B, 1) to match model outputs (B, 1)
        for key in ("height", "agb"):
            if key in batch:
                t = batch[key]
                if t.dim() == 1:
                    t = t.unsqueeze(-1)
                out[key] = t

        # crown_area: store under both "crown_area" (for MAE in _validate)
        # and "crown" (for UncertaintyWeightedMultiTaskLoss)
        if "crown_area" in batch:
            t = batch["crown_area"]
            if t.dim() == 1:
                t = t.unsqueeze(-1)
            out["crown_area"] = t
            out["crown"] = t

        return out

    def _current_lr(self) -> float:
        """Return the current learning rate from the first param group."""
        return float(self.optimizer.param_groups[0]["lr"])

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def history(self) -> dict[str, list[float]]:
        """Training history accumulated so far."""
        return dict(self._history)

    @property
    def global_step(self) -> int:
        """Total number of optimiser steps taken."""
        return self._global_step
