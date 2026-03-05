"""
test_shapes.py
==============
Shape-contract tests for all model components.

These tests verify that each module respects the exact tensor shapes
specified in the architecture constraints without requiring GPU or
trained weights. They serve as the first line of regression protection
when any model module is implemented.

All tests are marked as XFAIL until the corresponding module is
implemented (NotImplementedError), then promoted to PASS.

NOTE: Tests pending — awaiting module implementations.
"""

from __future__ import annotations

import pytest
import torch


# ──────────────────────────────────────────────────────────────────────
# Fixture: random input tensors matching architecture constraints
# ──────────────────────────────────────────────────────────────────────

BATCH = 4
HS_CHANNELS = 34
HS_H = HS_W = 32
LIDAR_C = 4
LIDAR_H = LIDAR_W = 16
LIDAR_D = 32
NUM_SPECIES = 10


@pytest.fixture
def hs_batch() -> torch.Tensor:
    """Hyperspectral batch of shape (B, 34, 32, 32)."""
    return torch.randn(BATCH, HS_CHANNELS, HS_H, HS_W)


@pytest.fixture
def lidar_batch() -> torch.Tensor:
    """LiDAR voxel batch of shape (B, 4, 16, 16, 32)."""
    return torch.randn(BATCH, LIDAR_C, LIDAR_H, LIDAR_W, LIDAR_D)


# ──────────────────────────────────────────────────────────────────────
# 3D-CNN backbone
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_3dcnn_output_shape(hs_batch: torch.Tensor) -> None:
    from models.spectral_spatial_3dcnn import SpectralSpatial3DCNN, SpectralSpatial3DCNNConfig
    model = SpectralSpatial3DCNN(SpectralSpatial3DCNNConfig())
    out = model(hs_batch)
    assert out.shape == (BATCH, 256), f"Expected (B, 256), got {out.shape}"


# ──────────────────────────────────────────────────────────────────────
# Transformer encoder
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_transformer_output_shape() -> None:
    from models.transformer_encoder import SpectralTransformerEncoder, TransformerEncoderConfig
    enc = SpectralTransformerEncoder(TransformerEncoderConfig())
    x = torch.randn(BATCH, 256)
    out = enc(x)
    assert out.shape == (BATCH, 256), f"Expected (B, 256), got {out.shape}"


# ──────────────────────────────────────────────────────────────────────
# LiDAR encoder
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_lidar_encoder_output_shape(lidar_batch: torch.Tensor) -> None:
    from models.lidar_branch import LiDAREncoder, LiDAREncoderConfig
    enc = LiDAREncoder(LiDAREncoderConfig())
    out = enc(lidar_batch)
    assert out.shape == (BATCH, 128), f"Expected (B, 128), got {out.shape}"


# ──────────────────────────────────────────────────────────────────────
# Fusion module
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_fusion_concat_output_shape() -> None:
    from models.fusion_module import FusionModule, FusionConfig
    fuse = FusionModule(FusionConfig(method="concat_project"))
    hs = torch.randn(BATCH, 256)
    lid = torch.randn(BATCH, 128)
    out = fuse(hs, lid)
    assert out.shape == (BATCH, 256), f"Expected (B, 256), got {out.shape}"


@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_fusion_cross_attention_output_shape() -> None:
    from models.fusion_module import FusionModule, FusionConfig
    fuse = FusionModule(FusionConfig(method="cross_attention"))
    hs = torch.randn(BATCH, 256)
    lid = torch.randn(BATCH, 128)
    out = fuse(hs, lid)
    assert out.shape == (BATCH, 256), f"Expected (B, 256), got {out.shape}"


# ──────────────────────────────────────────────────────────────────────
# Multi-task head
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.xfail(raises=NotImplementedError, strict=True)
def test_multitask_head_output_shapes() -> None:
    from models.multitask_head import MultiTaskHead, MultiTaskHeadConfig
    head = MultiTaskHead(MultiTaskHeadConfig(num_species=NUM_SPECIES))
    fused = torch.randn(BATCH, 256)
    out = head(fused)
    assert out["species_logits"].shape == (BATCH, NUM_SPECIES)
    assert out["height"].shape         == (BATCH, 1)
    assert out["crown_area"].shape     == (BATCH, 1)
    assert out["agb"].shape            == (BATCH, 1)
