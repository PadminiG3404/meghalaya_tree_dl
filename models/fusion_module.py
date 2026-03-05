"""
fusion_module.py
================
Multimodal feature-level fusion of hyperspectral and LiDAR embeddings.

Fusion modes (``FusionConfig.fusion_type``)
-------------------------------------------
"concat"
    Concatenate both feature vectors → Linear projection → output.
    Input:  (B, D_h), (B, D_l)
    Concat: (B, D_h + D_l)
    Output: (B, D_out)

"cross_attention"
    Project both modalities to a shared embedding space, then apply
    cross-attention:
        Query  = hyperspectral token   (B, 1, embed_dim)
        Key    = LiDAR token           (B, 1, embed_dim)
        Value  = LiDAR token           (B, 1, embed_dim)
    Residual + LayerNorm on attended query, then project to D_out.
    Output: (B, D_out)

"hyp_only"
    Ignore LiDAR — project hyperspectral features directly.
    Output: (B, D_out)

"lidar_only"
    Ignore hyperspectral — project LiDAR features directly.
    Output: (B, D_out)

Design
------
- No classifier logic — pure feature transformation.
- ``output_dim`` property exposes D_out for downstream modules.
- All dims configurable; no hardcoded values.
- AMP-safe: no explicit dtype coercion.
- Supports ablation by switching ``fusion_type`` at construction time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch import Tensor

log = logging.getLogger(__name__)

# Supported fusion strategies as a frozenset for O(1) membership test
_FUSION_TYPES = frozenset({"concat", "cross_attention", "hyp_only", "lidar_only"})


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class FusionConfig:
    """Configuration for :class:`FusionModule`.

    Attributes
    ----------
    fusion_type:
        Fusion strategy — one of ``{"concat", "cross_attention",
        "hyp_only", "lidar_only"}``.
    hyp_dim:
        Dimensionality of the hyperspectral input feature vector.
    lidar_dim:
        Dimensionality of the LiDAR input feature vector.
    output_dim:
        Dimensionality of the fused output vector passed downstream.
    cross_attn_heads:
        Number of attention heads for ``"cross_attention"`` mode.
        Must evenly divide ``cross_attn_embed_dim``.
    cross_attn_embed_dim:
        Common projection dimensionality used before cross-attention.
        Both modalities are projected to this size.  Default 128.
    dropout:
        Dropout rate applied in projection MLP and cross-attention.
    debug:
        Log tensor shapes during forward pass when True.
    """

    fusion_type: Literal[
        "concat", "cross_attention", "hyp_only", "lidar_only"
    ] = "concat"
    hyp_dim: int = 256
    lidar_dim: int = 128
    output_dim: int = 256
    cross_attn_heads: int = 4
    cross_attn_embed_dim: int = 128
    dropout: float = 0.1
    debug: bool = False

    def __post_init__(self) -> None:
        if self.fusion_type not in _FUSION_TYPES:
            raise ValueError(
                f"fusion_type must be one of {sorted(_FUSION_TYPES)}, "
                f"got '{self.fusion_type}'."
            )
        if self.hyp_dim <= 0:
            raise ValueError(
                f"hyp_dim must be > 0, got {self.hyp_dim}."
            )
        if self.lidar_dim <= 0:
            raise ValueError(
                f"lidar_dim must be > 0, got {self.lidar_dim}."
            )
        if self.output_dim <= 0:
            raise ValueError(
                f"output_dim must be > 0, got {self.output_dim}."
            )
        if self.cross_attn_embed_dim % self.cross_attn_heads != 0:
            raise ValueError(
                f"cross_attn_embed_dim ({self.cross_attn_embed_dim}) must be "
                f"divisible by cross_attn_heads ({self.cross_attn_heads})."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"dropout must be in [0, 1), got {self.dropout}."
            )


# ---------------------------------------------------------------------------
# Internal building blocks
# ---------------------------------------------------------------------------

def _make_projector(
    in_dim: int,
    out_dim: int,
    dropout: float,
) -> nn.Sequential:
    """Two-layer MLP projector: Linear → LayerNorm → GELU → Dropout → Linear."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim * 2),
        nn.LayerNorm(out_dim * 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(out_dim * 2, out_dim),
    )


# ---------------------------------------------------------------------------
# Main fusion module
# ---------------------------------------------------------------------------

class FusionModule(nn.Module):
    """Multimodal feature-level fusion of hyperspectral and LiDAR descriptors.

    Parameters
    ----------
    config:
        Validated :class:`FusionConfig` instance.

    Raises
    ------
    ValueError
        If ``config.fusion_type`` is not a supported strategy, or any
        dimension constraint is violated (see :class:`FusionConfig`).

    Properties
    ----------
    output_dim : int
        Dimensionality of the fused output vector.
    fusion_type : str
        Active fusion strategy string.

    Examples
    --------
    >>> cfg = FusionConfig(fusion_type="concat", hyp_dim=256, lidar_dim=128)
    >>> fuse = FusionModule(cfg)
    >>> hyp = torch.randn(8, 256); lid = torch.randn(8, 128)
    >>> out = fuse(hyp, lid)
    >>> assert out.shape == (8, 256)

    >>> cfg_ca = FusionConfig(fusion_type="cross_attention")
    >>> fuse_ca = FusionModule(cfg_ca)
    >>> out_ca = fuse_ca(hyp, lid)
    >>> assert out_ca.shape == (8, 256)

    >>> cfg_h = FusionConfig(fusion_type="hyp_only", hyp_dim=256)
    >>> fuse_h = FusionModule(cfg_h)
    >>> assert fuse_h(hyp, lid).shape == (8, 256)
    """

    def __init__(self, config: FusionConfig) -> None:
        super().__init__()
        self.config = config

        ft = config.fusion_type

        # ------------------------------------------------------------------
        # "concat" — concatenate both vectors then project
        # Input dim: hyp_dim + lidar_dim
        # ------------------------------------------------------------------
        if ft == "concat":
            concat_dim = config.hyp_dim + config.lidar_dim
            self.projector = _make_projector(
                concat_dim, config.output_dim, config.dropout
            )

        # ------------------------------------------------------------------
        # "cross_attention"
        # Both modalities → shared embed_dim → MHA (hyp attends lidar)
        # → residual + LN → project to output_dim
        # ------------------------------------------------------------------
        elif ft == "cross_attention":
            ed = config.cross_attn_embed_dim  # common embedding dim

            # Input projection: bring each modality to common embed_dim
            self.hyp_proj    = nn.Linear(config.hyp_dim,   ed, bias=False)
            self.lidar_proj  = nn.Linear(config.lidar_dim, ed, bias=False)

            # Cross-attention: Query=hyp, Key/Value=lidar
            # batch_first=True → inputs/outputs are (B, seq, embed)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=ed,
                num_heads=config.cross_attn_heads,
                dropout=config.dropout,
                bias=True,
                batch_first=True,
            )
            self.attn_dropout = nn.Dropout(config.dropout)
            self.norm = nn.LayerNorm(ed)

            # Final projection: attended embedding → output_dim
            self.projector = _make_projector(ed, config.output_dim, config.dropout)

        # ------------------------------------------------------------------
        # "hyp_only" — project hyperspectral features, ignore LiDAR
        # ------------------------------------------------------------------
        elif ft == "hyp_only":
            self.projector = _make_projector(
                config.hyp_dim, config.output_dim, config.dropout
            )

        # ------------------------------------------------------------------
        # "lidar_only" — project LiDAR features, ignore hyperspectral
        # ------------------------------------------------------------------
        elif ft == "lidar_only":
            self.projector = _make_projector(
                config.lidar_dim, config.output_dim, config.dropout
            )

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """Xavier uniform init on Linear layers; ones/zeros on LayerNorm."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    @property
    def output_dim(self) -> int:
        """Dimensionality of the fused output vector."""
        return self.config.output_dim

    @property
    def fusion_type(self) -> str:
        """Active fusion strategy."""
        return self.config.fusion_type

    # ------------------------------------------------------------------
    def forward(
        self,
        hyp_feat: Tensor,
        lidar_feat: Tensor,
    ) -> Tensor:
        """Fuse hyperspectral and LiDAR feature vectors.

        Parameters
        ----------
        hyp_feat:
            Hyperspectral embedding of shape ``(B, hyp_dim)``.
        lidar_feat:
            LiDAR embedding of shape ``(B, lidar_dim)``.
            Ignored (but still validated for batch-size consistency) when
            ``fusion_type == "hyp_only"``.
            Similarly, ``hyp_feat`` is validated but unused for
            ``"lidar_only"``.

        Returns
        -------
        Tensor
            Fused feature vector of shape ``(B, output_dim)``.

        Raises
        ------
        ValueError
            If ``hyp_feat`` or ``lidar_feat`` has wrong ``ndim``,
            mismatched batch sizes, or wrong feature dimension.
        """
        # ------------------------------------------------------------------
        # Input validation
        # ------------------------------------------------------------------
        if hyp_feat.ndim != 2:
            raise ValueError(
                f"hyp_feat must be 2-D (B, hyp_dim), got {hyp_feat.ndim}-D."
            )
        if lidar_feat.ndim != 2:
            raise ValueError(
                f"lidar_feat must be 2-D (B, lidar_dim), got {lidar_feat.ndim}-D."
            )

        B_h, D_h = hyp_feat.shape
        B_l, D_l = lidar_feat.shape

        if B_h != B_l:
            raise ValueError(
                f"Batch size mismatch: hyp_feat has B={B_h}, "
                f"lidar_feat has B={B_l}."
            )
        B = B_h

        if D_h != self.config.hyp_dim:
            raise ValueError(
                f"hyp_feat dim={D_h} does not match "
                f"config.hyp_dim={self.config.hyp_dim}."
            )
        if D_l != self.config.lidar_dim:
            raise ValueError(
                f"lidar_feat dim={D_l} does not match "
                f"config.lidar_dim={self.config.lidar_dim}."
            )

        debug = self.config.debug
        if debug:
            log.debug(
                "FusionModule[%s] — hyp: %s  lidar: %s",
                self.config.fusion_type, hyp_feat.shape, lidar_feat.shape,
            )

        ft = self.config.fusion_type

        # ------------------------------------------------------------------
        # "concat" — [hyp ‖ lidar] → projector
        # ------------------------------------------------------------------
        if ft == "concat":
            fused = torch.cat([hyp_feat, lidar_feat], dim=1)
            # fused: (B, hyp_dim + lidar_dim)
            assert fused.shape == (B, self.config.hyp_dim + self.config.lidar_dim), (
                f"Concat shape error: expected "
                f"({B}, {self.config.hyp_dim + self.config.lidar_dim}), "
                f"got {tuple(fused.shape)}"
            )
            if debug:
                log.debug("  concat: %s", fused.shape)
            out = self.projector(fused)
            # out: (B, output_dim)

        # ------------------------------------------------------------------
        # "cross_attention" — hyp attends lidar → residual+LN → projector
        # ------------------------------------------------------------------
        elif ft == "cross_attention":
            ed = self.config.cross_attn_embed_dim

            # Project to shared embedding space
            hyp_e   = self.hyp_proj(hyp_feat)     # (B, ed)
            lidar_e = self.lidar_proj(lidar_feat)  # (B, ed)

            # Unsqueeze to sequence length 1: (B, 1, ed) each
            # Q = hyperspectral, K = V = LiDAR
            q = hyp_e.unsqueeze(1)    # (B, 1, ed)
            k = lidar_e.unsqueeze(1)  # (B, 1, ed)
            v = lidar_e.unsqueeze(1)  # (B, 1, ed)

            # Cross-attention: hyperspectral query attends to LiDAR context
            attn_out, _ = self.cross_attn(
                query=q, key=k, value=v, need_weights=False
            )
            # attn_out: (B, 1, ed)

            attn_out = self.attn_dropout(attn_out)

            # Residual connection on the query (hyperspectral)
            attended = q + attn_out        # (B, 1, ed)
            attended = self.norm(attended) # (B, 1, ed) — LayerNorm

            # Squeeze back: (B, ed)
            fused = attended.squeeze(1)
            assert fused.shape == (B, ed), (
                f"Cross-attention fused shape error: expected ({B}, {ed}), "
                f"got {tuple(fused.shape)}"
            )
            if debug:
                log.debug("  cross_attn attended: %s", fused.shape)
            out = self.projector(fused)
            # out: (B, output_dim)

        # ------------------------------------------------------------------
        # "hyp_only" — project hyperspectral; LiDAR is validated but unused
        # ------------------------------------------------------------------
        elif ft == "hyp_only":
            if debug:
                log.debug("  hyp_only — ignoring lidar_feat")
            out = self.projector(hyp_feat)
            # out: (B, output_dim)

        # ------------------------------------------------------------------
        # "lidar_only" — project LiDAR; hyperspectral is validated but unused
        # ------------------------------------------------------------------
        elif ft == "lidar_only":
            if debug:
                log.debug("  lidar_only — ignoring hyp_feat")
            out = self.projector(lidar_feat)
            # out: (B, output_dim)

        else:
            # Should never reach here — caught by FusionConfig.__post_init__
            raise RuntimeError(f"Unhandled fusion_type='{ft}'.")  # pragma: no cover

        # ------------------------------------------------------------------
        # Output shape assertion
        # ------------------------------------------------------------------
        assert out.shape == (B, self.config.output_dim), (
            f"FusionModule output shape error: expected "
            f"({B}, {self.config.output_dim}), got {tuple(out.shape)}"
        )
        if debug:
            log.debug("  output: %s", out.shape)

        return out   # (B, output_dim)
