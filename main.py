"""
main.py
=======
Experiment orchestrator for:
"Deep Learning for Tree Species Identification and Structural Parameter
Extraction in Meghalaya using UAV Hyperspectral and LiDAR imagery."

Responsibilities
----------------
1.  Load and validate YAML configuration
2.  Fix seeds (Python / NumPy / PyTorch / cuDNN)
3.  Initialise dataset objects from processed HDF5 files
4.  Perform spatial split on tree coordinate DataFrame
5.  Create PyTorch DataLoaders (train / val / test)
6.  Assemble multi-modal multi-task model
7.  Build UncertaintyWeightedMultiTaskLoss
8.  Initialise Trainer
9.  Start training (trainer.fit)
10. Run evaluation on test partition
11. Persist results (JSON + CSV)

Constraints
-----------
- No model architecture logic (all in models/)
- No training loop logic (all in training/trainer.py)
- No hardcoded paths (all from config.yaml)
- Clean CLI entry-point with --config / --mode / --ckpt
- Proper structured logging throughout

Usage
-----
    python main.py --config configs/config.yaml --mode train
    python main.py --config configs/config.yaml --mode evaluate --ckpt checkpoints/best_model.pt
    python main.py --config configs/config.yaml --mode preprocess
    python main.py --config configs/config.yaml --mode predict  --ckpt checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# ---------------------------------------------------------------------------
# Project root on sys.path so all sub-packages resolve cleanly
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from configs import load_config  # noqa: E402

# ---------------------------------------------------------------------------
# Deferred module imports (allow partial-stub environments to import main)
# ---------------------------------------------------------------------------
def _import_preprocessing():
    from preprocessing.hyperspectral_preprocess import (
        HyperspectralPreprocessor, HyperspectralPreprocessConfig,
    )
    from preprocessing.lidar_preprocess import (
        LiDARPreprocessor, LiDARPreprocessConfig,
    )
    return HyperspectralPreprocessor, HyperspectralPreprocessConfig, \
           LiDARPreprocessor, LiDARPreprocessConfig


def _import_models():
    from models.spectral_spatial_3dcnn import SpectralSpatial3DCNN, SpectralSpatial3DCNNConfig
    from models.transformer_encoder import SpectralTransformerEncoder, TransformerEncoderConfig
    from models.lidar_branch import LiDAREncoder, LiDAREncoderConfig
    from models.fusion_module import FusionModule, FusionConfig
    from models.multitask_head import MultiTaskHead, MultiTaskHeadConfig
    return (
        SpectralSpatial3DCNN, SpectralSpatial3DCNNConfig,
        SpectralTransformerEncoder, TransformerEncoderConfig,
        LiDAREncoder, LiDAREncoderConfig,
        FusionModule, FusionConfig,
        MultiTaskHead, MultiTaskHeadConfig,
    )


def _import_training():
    from training.losses import (
        UncertaintyWeightedMultiTaskLoss,
        FocalLoss, FocalLossConfig,
        HuberLoss, LogMSELoss,
    )
    from training.spatial_split import SpatialSplitter, SpatialSplitConfig
    from training.trainer import Trainer, TrainerConfig
    return (
        UncertaintyWeightedMultiTaskLoss,
        FocalLoss, FocalLossConfig,
        HuberLoss, LogMSELoss,
        SpatialSplitter, SpatialSplitConfig,
        Trainer, TrainerConfig,
    )


def _import_dataset():
    from data.hdf5_dataset import MeghalayaHDF5Dataset
    return MeghalayaHDF5Dataset


# ======================================================================
# Logging setup
# ======================================================================

def setup_logging(log_dir: str | Path, level: int = logging.INFO) -> None:
    """Configure root logger to write to *log_dir/run.log* and stdout.

    Parameters
    ----------
    log_dir:
        Directory in which to create ``run.log``.
    level:
        Python logging level (default INFO).
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"run_{int(time.time())}.log"

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # stdout handler
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(level)
    sh.setFormatter(fmt)

    # file handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)

    # clear existing handlers to avoid duplicates on re-import
    root_logger.handlers.clear()
    root_logger.addHandler(sh)
    root_logger.addHandler(fh)

    logging.info("Logging initialised. Log file: %s", log_file)


log = logging.getLogger(__name__)


# ======================================================================
# Seed management
# ======================================================================

def fix_seeds(seed: int) -> None:
    """Set all random seeds for full determinism.

    Covers Python ``random``, NumPy, PyTorch (CPU + all CUDA devices),
    ``PYTHONHASHSEED``, and cuDNN deterministic mode.

    Parameters
    ----------
    seed:
        Integer seed value from ``cfg["project"]["seed"]``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True   # type: ignore[attr-defined]
    torch.backends.cudnn.benchmark     = False  # type: ignore[attr-defined]
    os.environ["PYTHONHASHSEED"] = str(seed)
    log.info("Global seed fixed to %d.", seed)


# ======================================================================
# Device resolution
# ======================================================================

def resolve_device(cfg: dict[str, Any]) -> torch.device:
    """Return the appropriate torch.device from config.

    Falls back to CPU with a warning if CUDA is requested but unavailable.

    Parameters
    ----------
    cfg:
        Top-level config dict; reads ``cfg["project"]["device"]``.
    """
    requested = cfg["project"].get("device", "cuda")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn(
            f"config.device='{requested}' requested but CUDA is unavailable "
            "— falling back to CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.device("cpu")
    device = torch.device(requested)
    log.info("Device: %s", device)
    if device.type == "cuda":
        log.info(
            "GPU: %s  |  VRAM: %.1f GB",
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_memory / 1e9,
        )
    return device


# ======================================================================
# Assembled model
# ======================================================================

class MeghalayaTreeModel(nn.Module):
    """End-to-end multi-modal multi-task model assembly.

    Chains the five sub-modules in order:
    1. SpectralSpatial3DCNN     : (B,34,32,32) → tokens (B,64,128)
    2. SpectralTransformerEncoder: (B,64,128)  → (B,64,128)
    3. LiDAREncoder             : (B,4,16,16,32) → (B,128)
    4. FusionModule             : (B,128)+(B,128) → (B,256)
    5. MultiTaskHead            : (B,256) → task dict

    No architectural logic is defined here — all layer definitions live
    in their respective models/ sub-modules.

    Parameters
    ----------
    cnn, transformer, lidar_encoder, fusion, head:
        Pre-built sub-module instances.
    """

    def __init__(
        self,
        cnn: nn.Module,
        transformer: nn.Module,
        lidar_encoder: nn.Module,
        fusion: nn.Module,
        head: nn.Module,
    ) -> None:
        super().__init__()
        self.cnn           = cnn
        self.transformer   = transformer
        self.lidar_encoder = lidar_encoder
        self.fusion        = fusion
        self.head          = head

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass through the full pipeline.

        Parameters
        ----------
        batch:
            Dict with keys ``"hs_patch"`` (B,34,32,32) and
            ``"lidar_voxel"`` (B,4,16,16,32).

        Returns
        -------
        dict[str, torch.Tensor]
            Multi-task predictions from :class:`MultiTaskHead`.
        """
        hs      = batch["hs_patch"]       # (B, 34, 32, 32)
        lidar   = batch["lidar_voxel"]    # (B,  4, 16, 16, 32)

        # Spectral branch -----------------------------------------------
        tokens  = self.cnn(hs)                                    # (B, 64, 128)
        tokens  = self.transformer(tokens)                        # (B, 64, 128)
        hyp_feat = tokens.mean(dim=1)                             # (B, 128)

        # LiDAR branch --------------------------------------------------
        lidar_feat = self.lidar_encoder(lidar)                    # (B, 128)

        # Fusion + prediction -------------------------------------------
        fused = self.fusion(hyp_feat, lidar_feat)                 # (B, 256)
        return self.head(fused)                                   # task dict


def build_model(cfg: dict[str, Any]) -> MeghalayaTreeModel:
    """Instantiate and return the full assembled model.

    Reads all sub-module hyperparameters from *cfg["model"]*.
    No values are hardcoded.

    Parameters
    ----------
    cfg:
        Top-level config dict.

    Returns
    -------
    MeghalayaTreeModel
    """
    (
        SpectralSpatial3DCNN, SpectralSpatial3DCNNConfig,
        SpectralTransformerEncoder, TransformerEncoderConfig,
        LiDAREncoder, LiDAREncoderConfig,
        FusionModule, FusionConfig,
        MultiTaskHead, MultiTaskHeadConfig,
    ) = _import_models()

    mc  = cfg["model"]
    dc  = cfg["data"]
    sc  = mc["spectral_spatial_3dcnn"]
    tc  = mc["transformer_encoder"]
    lc  = mc["lidar_branch"]
    fc  = mc["fusion_module"]
    hc  = mc["multitask_head"]

    # 1. Spectral-spatial 3D-CNN  (config has no base_filters/dropout)
    cnn = SpectralSpatial3DCNN(
        SpectralSpatial3DCNNConfig(
            in_channels = dc["hyperspectral_channels"],
        )
    )
    token_dim = cnn.token_dim        # 128 (sourced from model, not config)
    n_tokens  = cnn.n_tokens         # 64

    # 2. Transformer encoder — operates on token sequences
    transformer = SpectralTransformerEncoder(
        TransformerEncoderConfig(
            embed_dim  = token_dim,
            num_heads  = tc.get("num_heads", 4),
            num_layers = tc.get("num_layers", 4),
            ffn_dim    = tc.get("ffn_dim", 256),
            dropout    = tc.get("dropout", 0.1),
            pre_norm   = tc.get("pre_norm", False),
        )
    )

    # 3. LiDAR branch
    lidar_encoder = LiDAREncoder(
        LiDAREncoderConfig(
            in_channels   = dc["lidar_voxel_channels"],
            base_filters  = lc.get("base_filters", 16),
            output_dim    = lc.get("output_dim", 128),
            dropout       = lc.get("dropout", 0.3),
        )
    )
    lidar_out_dim = lc.get("output_dim", 128)

    # 4. Fusion module
    fusion_method_map = {
        "concat_project": "concat",
        "concat":         "concat",
        "cross_attention": "cross_attention",
        "hyp_only":       "hyp_only",
        "lidar_only":     "lidar_only",
    }
    fusion_type = fusion_method_map.get(fc.get("method", "concat"), "concat")
    fusion = FusionModule(
        FusionConfig(
            hyp_dim        = token_dim,
            lidar_dim      = lidar_out_dim,
            output_dim     = fc.get("fused_dim", 256),
            fusion_type    = fusion_type,
        )
    )
    fused_dim = fusion.output_dim

    # 5. Multi-task prediction head
    head = MultiTaskHead(
        MultiTaskHeadConfig(
            fused_dim     = fused_dim,
            num_classes   = dc["num_species"],
            trunk_mid_dim = hc.get("hidden_dim", 256),
            trunk_out_dim = hc.get("trunk_out_dim", 128),
            dropout       = hc.get("dropout", 0.4),
        )
    )

    model = MeghalayaTreeModel(cnn, transformer, lidar_encoder, fusion, head)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(
        "Model assembled — trainable parameters: %s",
        f"{n_params:,}",
    )
    return model


# ======================================================================
# Loss factory
# ======================================================================

def build_loss(cfg: dict[str, Any]) -> nn.Module:
    """Build the multi-task loss from configuration.

    Returns UncertaintyWeightedMultiTaskLoss when
    ``cfg["loss"]["uncertainty_weighting"]`` is True (default), otherwise
    a plain sum of task losses.

    Parameters
    ----------
    cfg:
        Top-level config dict.
    """
    (
        UncertaintyWeightedMultiTaskLoss,
        FocalLoss, FocalLossConfig,
        HuberLoss, LogMSELoss,
        *_,
    ) = _import_training()

    lc = cfg["loss"]

    focal = FocalLoss(
        FocalLossConfig(
            gamma     = lc["focal"].get("gamma", 2.0),
            reduction = "mean",
        ),
        alpha = lc["focal"].get("alpha", None),   # alpha is a FocalLoss constructor arg, not config field
    )
    huber   = HuberLoss(delta=lc["huber"].get("delta", 1.0), reduction="mean")
    log_mse = LogMSELoss(reduction="mean")

    if lc.get("uncertainty_weighting", True):
        criterion = UncertaintyWeightedMultiTaskLoss(
            species_loss = focal,
            height_loss  = huber,
            crown_loss   = log_mse,
            agb_loss     = huber,
        )
        log.info("Loss: UncertaintyWeightedMultiTaskLoss (learnable σ per task).")
    else:
        # Minimal fallback — plain additive combination
        class _SumLoss(nn.Module):
            def __init__(self, sp, ht, cr, ag):
                super().__init__()
                self.sp, self.ht, self.cr, self.ag = sp, ht, cr, ag

            def forward(self, preds, targets):
                sp = self.sp(preds["species"], targets["species_label"].long())
                ht = self.ht(preds["height"].squeeze(1), targets["height"].float())
                cr = self.cr(preds["crown"].squeeze(1),  targets["crown_area"].float())
                ag = self.ag(preds["agb"].squeeze(1),    targets["agb"].float())
                total = sp + ht + cr + ag
                return total, {"total": total, "species": sp, "height": ht,
                               "crown": cr, "agb": ag}

        criterion = _SumLoss(focal, huber, log_mse, huber)
        log.info("Loss: plain additive sum of task losses.")

    return criterion


# ======================================================================
# DataLoader factory
# ======================================================================

def build_dataloaders(
    cfg: dict[str, Any],
    train_indices: Any,
    val_indices: Any,
    test_indices: Any,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train / val / test DataLoaders from HDF5 datasets.

    Parameters
    ----------
    cfg:
        Top-level config dict.
    train_indices, val_indices, test_indices:
        Integer index arrays from :class:`SpatialSplitter`.

    Returns
    -------
    tuple[DataLoader, DataLoader, DataLoader]
        (train_loader, val_loader, test_loader)
    """
    MeghalayaHDF5Dataset = _import_dataset()

    paths = cfg["paths"]
    tc    = cfg["training"]
    bs    = tc["batch_size"]
    nw    = tc["num_workers"]
    pm    = tc.get("pin_memory", True)

    def _make_loader(hdf5_path: str, indices, shuffle: bool) -> DataLoader:
        dataset    = MeghalayaHDF5Dataset(hdf5_path=hdf5_path)
        subset     = Subset(dataset, indices.tolist())
        return DataLoader(
            subset,
            batch_size  = bs,
            shuffle     = shuffle,
            num_workers = nw,
            pin_memory  = pm and torch.cuda.is_available(),
            drop_last   = shuffle,   # drop last incomplete train batch
        )

    train_loader = _make_loader(paths["hdf5_train"], train_indices, shuffle=True)
    val_loader   = _make_loader(paths["hdf5_val"],   val_indices,   shuffle=False)
    test_loader  = _make_loader(paths["hdf5_test"],  test_indices,  shuffle=False)

    log.info(
        "DataLoaders — train: %d batches  val: %d batches  test: %d batches  "
        "(batch_size=%d  num_workers=%d)",
        len(train_loader), len(val_loader), len(test_loader), bs, nw,
    )
    return train_loader, val_loader, test_loader


# ======================================================================
# Spatial split
# ======================================================================

def perform_spatial_split(cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Load tree coordinate CSV and return train/val/test row indices.

    Reads ``cfg["paths"]["tree_coords_csv"]`` — a CSV with at minimum
    columns: ``tree_id``, ``x``, ``y``, ``species_label``.

    Parameters
    ----------
    cfg:
        Top-level config dict.

    Returns
    -------
    tuple[NDArray, NDArray, NDArray]
        (train_indices, val_indices, test_indices) — zero-based row positions.
    """
    import pandas as pd

    (
        *_, SpatialSplitter, SpatialSplitConfig, _Trainer, _TrainerConfig,
    ) = _import_training()

    coords_path = cfg["paths"].get("tree_coords_csv")
    if coords_path is None:
        raise FileNotFoundError(
            "cfg['paths']['tree_coords_csv'] is not set. "
            "Add the path to your tree coordinate CSV in configs/config.yaml."
        )
    coords_path = Path(coords_path)
    if not coords_path.exists():
        raise FileNotFoundError(f"Tree coordinates CSV not found: {coords_path.resolve()}")

    df = pd.read_csv(coords_path)
    log.info(
        "Loaded tree coordinates: %d trees from %s", len(df), coords_path
    )

    sc = cfg["data"]["spatial_split"]
    split_cfg = SpatialSplitConfig(
        method       = sc.get("method", "grid"),
        grid_size_m  = sc.get("grid_size_m", sc.get("block_size_m", 25.0)),
        train_ratio  = sc.get("train_ratio", 0.60),
        val_ratio    = sc.get("val_ratio",   0.20),
        test_ratio   = sc.get("test_ratio",  0.20),
        buffer_m     = sc.get("buffer_m",    500.0),
        stratify     = sc.get("stratify",    True),
        seed         = cfg["project"]["seed"],
    )
    splitter = SpatialSplitter(split_cfg)
    indices  = splitter.split(df)

    log.info(
        "Spatial split complete — train: %d  val: %d  test: %d trees",
        len(indices["train"]), len(indices["val"]), len(indices["test"]),
    )

    # Diagnostics
    import numpy as np
    coords_np = df[["x", "y"]].to_numpy(np.float64)
    diag = splitter.validate_split(coords_np, indices)
    log.info(
        "Split diagnostics — min_dist train–test: %.1f m  "
        "train–val: %.1f m  (buffer: %.0f m)",
        diag["min_dist_train_test"],
        diag["min_dist_train_val"],
        split_cfg.buffer_m,
    )
    return indices["train"], indices["val"], indices["test"]


# ======================================================================
# Mode handlers
# ======================================================================

def run_preprocess(cfg: dict[str, Any]) -> None:
    """Execute the full hyperspectral + LiDAR preprocessing pipeline.

    Reads raw input paths and writes processed HDF5 / GeoTIFF outputs
    as configured in ``cfg["paths"]`` and ``cfg["preprocessing"]``.

    Parameters
    ----------
    cfg:
        Parsed configuration dictionary.
    """
    log.info("=== Mode: preprocess ===")

    (
        HyperspectralPreprocessor, HyperspectralPreprocessConfig,
        LiDARPreprocessor, LiDARPreprocessConfig,
    ) = _import_preprocessing()

    pc_hs  = cfg["preprocessing"]["hyperspectral"]
    pc_lid = cfg["preprocessing"]["lidar"]
    paths  = cfg["paths"]

    # ---- LiDAR preprocessing -----------------------------------------
    log.info("--- Starting LiDAR preprocessing ---")
    lidar_cfg = LiDARPreprocessConfig(
        raw_dir           = paths["raw_lidar_dir"],
        processed_dir     = paths["processed_dir"],
        voxel_resolution_m = pc_lid.get("voxel_resolution_m", 0.5),
        height_clip_min   = pc_lid.get("height_clip_min", 0.5),
        height_clip_max   = pc_lid.get("height_clip_max", 45.0),
        intensity_normalize = pc_lid.get("intensity_normalize", True),
    )
    lidar_preprocessor = LiDARPreprocessor(lidar_cfg)
    lidar_preprocessor.run()
    log.info("LiDAR preprocessing complete.")

    # ---- Hyperspectral preprocessing ---------------------------------
    log.info("--- Starting hyperspectral preprocessing ---")
    hs_cfg = HyperspectralPreprocessConfig(
        raw_dir          = paths["raw_hyperspectral_dir"],
        processed_dir    = paths["processed_dir"],
        remove_water_bands = pc_hs.get("remove_water_bands", True),
        water_band_indices = pc_hs.get("water_band_indices", []),
        normalization    = pc_hs.get("normalization", "per_channel_zscore"),
    )
    hs_preprocessor = HyperspectralPreprocessor(hs_cfg)
    hs_preprocessor.run()
    log.info("Hyperspectral preprocessing complete.")

    log.info("=== Preprocessing finished ===")


def run_train(cfg: dict[str, Any], wandb_run_id: str | None = None) -> None:
    """Instantiate all pipeline components and execute the training loop.

    Steps
    -----
    1. Resolve device and seed.
    2. Perform spatial split → DataLoaders.
    3. Build model → device.
    4. Build loss.
    5. Build optimizer (AdamW) and scheduler (CosineAnnealingLR).
    6. Initialise Trainer.
    7. Call trainer.fit().
    8. Log final history to JSON.

    Parameters
    ----------
    cfg:
        Parsed configuration dictionary.
    wandb_run_id:
        Optional W&B run ID to resume an existing run.
    """
    log.info("=== Mode: train ===")

    device = resolve_device(cfg)
    fix_seeds(cfg["project"]["seed"])

    # ---- Spatial split + DataLoaders ---------------------------------
    train_idx, val_idx, test_idx = perform_spatial_split(cfg)
    train_loader, val_loader, _ = build_dataloaders(
        cfg, train_idx, val_idx, test_idx
    )

    # ---- Model -------------------------------------------------------
    model = build_model(cfg).to(device)

    # ---- Loss --------------------------------------------------------
    criterion = build_loss(cfg).to(device)

    # ---- Optimizer ---------------------------------------------------
    tc   = cfg["training"]
    oc   = tc["optimizer"]
    betas = tuple(oc.get("betas", [0.9, 0.999]))
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr           = oc.get("lr",           1e-4),
        weight_decay = oc.get("weight_decay", 1e-4),
        betas        = betas,
    )
    log.info(
        "Optimizer: AdamW  lr=%.2e  weight_decay=%.2e  betas=%s",
        oc.get("lr", 1e-4), oc.get("weight_decay", 1e-4), betas,
    )

    # ---- Scheduler ---------------------------------------------------
    sched_cfg = tc["scheduler"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max   = sched_cfg.get("T_max",   tc["epochs"]),
        eta_min = sched_cfg.get("eta_min", 1e-7),
    )
    log.info(
        "Scheduler: CosineAnnealingLR  T_max=%d  eta_min=%.2e",
        sched_cfg.get("T_max", tc["epochs"]),
        sched_cfg.get("eta_min", 1e-7),
    )

    # ---- Trainer -----------------------------------------------------
    (
        *_, Trainer, TrainerConfig,
    ) = _import_training()

    es   = tc["early_stopping"]
    ckpt = tc["checkpoint"]
    wc   = cfg["wandb"]

    trainer_cfg = TrainerConfig(
        epochs                  = tc["epochs"],
        gradient_clip_norm      = tc.get("gradient_clip_norm", 1.0),
        mixed_precision         = cfg["project"].get("mixed_precision", True),
        device                  = str(device),
        checkpoint_dir          = cfg["paths"]["checkpoint_dir"],
        log_dir                 = cfg["paths"]["log_dir"],
        save_top_k              = ckpt.get("save_top_k", 3),
        early_stopping_patience = es.get("patience", 20),
        seed                    = cfg["project"]["seed"],
        wandb_enabled           = wc.get("enabled", True),
        wandb_project           = wc.get("project", "meghalaya-tree-dl"),
        wandb_entity            = wc.get("entity", None),
        log_grad_norm           = wc.get("log_grad_norm", True),
    )

    trainer = Trainer(
        model        = model,
        optimizer    = optimizer,
        scheduler    = scheduler,
        criterion    = criterion,
        train_loader = train_loader,
        val_loader   = val_loader,
        config       = trainer_cfg,
    )

    # Resume W&B run if requested
    if wandb_run_id is not None and wc.get("enabled", True):
        log.info("Resuming W&B run: %s", wandb_run_id)
        try:
            import wandb  # type: ignore[import]
            if trainer._wandb_run is not None:
                trainer._wandb_run.config.update({"resumed_run_id": wandb_run_id})
        except ImportError:
            pass

    # ---- Fit ---------------------------------------------------------
    history = trainer.fit()

    # ---- Persist training history ------------------------------------
    log_dir  = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    hist_path = log_dir / "training_history.json"
    with hist_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.items()},
            fh,
            indent=2,
        )
    log.info("Training history saved to %s", hist_path)
    log.info(
        "=== Training complete — best val_f1=%.4f ===",
        max(history.get("val_f1_macro", [0.0])),
    )


def run_evaluate(cfg: dict[str, Any], ckpt_path: str) -> None:
    """Load checkpoint and evaluate on the held-out test partition.

    Computes and logs: OA, F1-macro, Cohen's kappa, per-class F1,
    MAE/RMSE for height / crown_area / AGB.
    Results are saved to ``cfg["paths"]["log_dir"]/eval_results.json``.

    Parameters
    ----------
    cfg:
        Parsed configuration dictionary.
    ckpt_path:
        Path to ``best_model.pt`` or any saved ``.pt`` checkpoint.
    """
    log.info("=== Mode: evaluate  ckpt=%s ===", ckpt_path)

    device = resolve_device(cfg)
    fix_seeds(cfg["project"]["seed"])

    # ---- Load model --------------------------------------------------
    model = build_model(cfg).to(device)

    ckpt_p = Path(ckpt_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p.resolve()}")

    state = torch.load(ckpt_p, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()
    ep = state.get("epoch", "?")
    vf = state.get("val_f1", "?")
    log.info("Checkpoint loaded (epoch=%s  val_f1=%s).", ep, vf)

    # ---- Test DataLoader --------------------------------------------
    train_idx, val_idx, test_idx = perform_spatial_split(cfg)
    _, _, test_loader = build_dataloaders(cfg, train_idx, val_idx, test_idx)

    # ---- Inference loop ----------------------------------------------
    all_sp_pred: list[np.ndarray] = []
    all_sp_true: list[np.ndarray] = []
    all_ht_pred: list[np.ndarray] = []
    all_ht_true: list[np.ndarray] = []
    all_cr_pred: list[np.ndarray] = []
    all_cr_true: list[np.ndarray] = []
    all_ag_pred: list[np.ndarray] = []
    all_ag_true: list[np.ndarray] = []

    with torch.no_grad():
        for batch in test_loader:
            batch = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            preds = model(batch)

            if "species" in preds:
                all_sp_pred.append(preds["species"].argmax(1).cpu().numpy())
                all_sp_true.append(batch["species_label"].long().cpu().numpy())
            if "height" in preds:
                all_ht_pred.append(preds["height"].squeeze(1).cpu().numpy())
                all_ht_true.append(batch["height"].float().cpu().numpy())
            if "crown" in preds:
                all_cr_pred.append(preds["crown"].squeeze(1).cpu().numpy())
                all_cr_true.append(batch["crown_area"].float().cpu().numpy())
            if "agb" in preds:
                all_ag_pred.append(preds["agb"].squeeze(1).cpu().numpy())
                all_ag_true.append(batch["agb"].float().cpu().numpy())

    # ---- Metrics -----------------------------------------------------
    results: dict[str, float] = {}

    if all_sp_pred:
        try:
            from sklearn.metrics import (           # type: ignore[import]
                accuracy_score, cohen_kappa_score,
                f1_score, classification_report,
            )
            y_pred = np.concatenate(all_sp_pred)
            y_true = np.concatenate(all_sp_true)
            results["oa"]          = float(accuracy_score(y_true, y_pred))
            results["f1_macro"]    = float(f1_score(y_true, y_pred, average="macro",   zero_division=0))
            results["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
            results["kappa"]       = float(cohen_kappa_score(y_true, y_pred))
            log.info(
                "Classification — OA=%.4f  F1-macro=%.4f  "
                "F1-weighted=%.4f  Kappa=%.4f",
                results["oa"], results["f1_macro"],
                results["f1_weighted"], results["kappa"],
            )
            log.info("\n%s", classification_report(y_true, y_pred, zero_division=0))
        except ImportError:
            log.warning("scikit-learn not available — skipping classification metrics.")

    def _regression_metrics(
        preds: list[np.ndarray],
        trues: list[np.ndarray],
        prefix: str,
    ) -> dict[str, float]:
        if not preds:
            return {}
        p = np.concatenate(preds)
        t = np.concatenate(trues)
        mae  = float(np.mean(np.abs(p - t)))
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        ss_res = np.sum((t - p) ** 2)
        ss_tot = np.sum((t - t.mean()) ** 2)
        r2 = float(1.0 - ss_res / (ss_tot + 1e-9))
        log.info(
            "%s — MAE=%.4f  RMSE=%.4f  R²=%.4f", prefix, mae, rmse, r2
        )
        return {
            f"{prefix}_mae":  mae,
            f"{prefix}_rmse": rmse,
            f"{prefix}_r2":   r2,
        }

    results.update(_regression_metrics(all_ht_pred, all_ht_true, "height"))
    results.update(_regression_metrics(all_cr_pred, all_cr_true, "crown_area"))
    results.update(_regression_metrics(all_ag_pred, all_ag_true, "agb"))

    # ---- Save results ------------------------------------------------
    log_dir   = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path  = log_dir / "eval_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info("Evaluation results saved to %s", out_path)
    log.info("=== Evaluation complete ===")


def run_predict(cfg: dict[str, Any], ckpt_path: str) -> None:
    """Generate predictions for all samples in the test HDF5 file.

    Outputs a CSV at ``cfg["paths"]["log_dir"]/predictions.csv`` with
    columns: ``tree_id``, ``predicted_species``, ``confidence``,
    ``pred_height``, ``pred_crown_area``, ``pred_agb``.

    Parameters
    ----------
    cfg:
        Parsed configuration dictionary.
    ckpt_path:
        Path to the model checkpoint.
    """
    log.info("=== Mode: predict  ckpt=%s ===", ckpt_path)

    import pandas as pd

    device = resolve_device(cfg)
    fix_seeds(cfg["project"]["seed"])

    # ---- Load model --------------------------------------------------
    model = build_model(cfg).to(device)
    ckpt_p = Path(ckpt_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p.resolve()}")
    state = torch.load(ckpt_p, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()
    log.info(
        "Checkpoint loaded (epoch=%s  val_f1=%s).",
        state.get("epoch", "?"),
        state.get("val_f1", "?"),
    )

    # ---- DataLoader (test partition) ---------------------------------
    MeghalayaHDF5Dataset = _import_dataset()
    test_dataset = MeghalayaHDF5Dataset(
        hdf5_path=cfg["paths"]["hdf5_test"]
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size  = cfg["training"]["batch_size"],
        shuffle     = False,
        num_workers = cfg["training"]["num_workers"],
        pin_memory  = torch.cuda.is_available(),
    )

    # ---- Inference ---------------------------------------------------
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            preds = model(batch)

            sp_logits  = preds.get("species")
            sp_probs   = torch.softmax(sp_logits, dim=-1) if sp_logits is not None else None
            sp_class   = sp_probs.argmax(dim=1) if sp_probs is not None else None
            confidence = sp_probs.max(dim=1).values if sp_probs is not None else None

            batch_size = next(iter(batch.values())).shape[0]
            tree_ids   = batch.get("tree_id", list(range(batch_size)))

            for i in range(batch_size):
                row: dict[str, Any] = {
                    "tree_id": tree_ids[i].item() if isinstance(tree_ids[i], torch.Tensor) else tree_ids[i],
                }
                if sp_class is not None:
                    row["predicted_species"] = int(sp_class[i].item())
                    row["confidence"]        = float(confidence[i].item())
                if "height" in preds:
                    row["pred_height"]     = float(preds["height"][i, 0].item())
                if "crown" in preds:
                    row["pred_crown_area"] = float(preds["crown"][i, 0].item())
                if "agb" in preds:
                    row["pred_agb"]        = float(preds["agb"][i, 0].item())
                rows.append(row)

    # ---- Save predictions --------------------------------------------
    pred_df   = pd.DataFrame(rows)
    log_dir   = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path  = log_dir / "predictions.csv"
    pred_df.to_csv(out_path, index=False)
    log.info(
        "Predictions saved: %d rows → %s", len(pred_df), out_path
    )
    log.info("=== Predict complete ===")


# ======================================================================
# CLI
# ======================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="meghalaya_tree_dl",
        description=(
            "Deep Learning for Tree Species Identification and "
            "Structural Parameter Extraction in Meghalaya — "
            "UAV Hyperspectral + LiDAR pipeline."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["preprocess", "train", "evaluate", "predict"],
        required=True,
        help="Pipeline execution mode.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Checkpoint path for 'evaluate' and 'predict' modes.",
    )
    parser.add_argument(
        "--wandb_run_id",
        type=str,
        default=None,
        help="Resume a specific W&B run by ID (train mode only).",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console / file log verbosity.",
    )
    return parser


# ======================================================================
# Entry point
# ======================================================================

def main() -> None:
    """Parse CLI arguments, load config, configure logging, dispatch mode."""
    parser = build_arg_parser()
    args   = parser.parse_args()

    # ---- Config -------------------------------------------------------
    cfg = load_config(args.config)

    # ---- Logging ------------------------------------------------------
    numeric_level = getattr(logging, args.log_level.upper(), logging.INFO)
    setup_logging(cfg["paths"]["log_dir"], level=numeric_level)

    log.info(
        "Project: %s v%s | seed=%d | device=%s",
        cfg["project"]["name"],
        cfg["project"]["version"],
        cfg["project"]["seed"],
        cfg["project"]["device"],
    )
    log.info("Config loaded from: %s", args.config)

    # ---- Validate ckpt requirement ------------------------------------
    if args.mode in ("evaluate", "predict") and args.ckpt is None:
        parser.error(f"--ckpt is required for mode '{args.mode}'.")

    # ---- Dispatch -----------------------------------------------------
    dispatch = {
        "preprocess": lambda: run_preprocess(cfg),
        "train":      lambda: run_train(cfg, args.wandb_run_id),
        "evaluate":   lambda: run_evaluate(cfg, args.ckpt),
        "predict":    lambda: run_predict(cfg, args.ckpt),
    }
    t0 = time.time()
    dispatch[args.mode]()
    log.info("Total wall time: %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
