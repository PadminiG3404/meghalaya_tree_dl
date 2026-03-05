"""
spectral_spatial_3dcnn.py
=========================
3D Convolutional Neural Network backbone for joint spectral-spatial feature
extraction from hyperspectral patch tensors.

Input tensor:   (B, 34, 32, 32)   — batch × spectral_channels × H × W
                Unsqueezed internally to (B, 1, 34, 32, 32) so that the
                spectral axis becomes the Conv3D depth dimension.
Output tensor:  (B, T, 128)       — batch × n_tokens × token_dim
                where T = T_d × T_h × T_w (default 4×4×4 = 64).

Architecture (strict order)
---------------------------
    Unsqueeze dim=1            (B, 34, 32, 32) → (B, 1, 34, 32, 32)

    Block 1:
        Conv3d(1 → 32, k=3, p=1)
        BatchNorm3d(32)
        ReLU(inplace=True)
        MaxPool3d(kernel_size=2, stride=2)   → (B, 32, 17, 16, 16)

    Block 2:
        Conv3d(32 → 64, k=3, p=1)
        BatchNorm3d(64)
        ReLU(inplace=True)                   → (B, 64, 17, 16, 16)

    Block 3:
        Conv3d(64 → 128, k=3, p=1)
        BatchNorm3d(128)
        ReLU(inplace=True)                   → (B, 128, 17, 16, 16)

    AdaptiveAvgPool3d((T_d, T_h, T_w))      → (B, 128, T_d, T_h, T_w)
    Flatten spatial dims                    → (B, T, 128)  T = T_d*T_h*T_w

Tokenisation output shape: (B, T, 128) — ready for Transformer encoder.

Weights: Kaiming normal initialisation on all Conv3d layers.
AMP-safe: no explicit dtype casting; all ops use torch.nn modules only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants — match preprocessing/hyperspectral_preprocess.py
# ---------------------------------------------------------------------------
SPECTRAL_CHANNELS: int = 34    # mandatory input channel count
PATCH_SIZE: int = 32           # mandatory spatial patch dimension
BACKBONE_FEATURE_DIM: int = 128  # output channel depth from Block 3


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class SpectralSpatial3DCNNConfig:
    """Configuration for the SpectralSpatial3DCNN backbone.

    Attributes
    ----------
    in_channels:
        Number of hyperspectral bands. Must equal 34.
    patch_size:
        Spatial patch side length (H = W). Must equal 32.
    pool_output_size:
        Output spatial dimensions ``(T_d, T_h, T_w)`` for AdaptiveAvgPool3d.
        Controls the number of tokens T = T_d × T_h × T_w passed to the
        Transformer.  Default ``(4, 4, 4)`` → 64 tokens.
    debug:
        If True, the forward method logs tensor shapes at every stage.
    """

    in_channels: int = SPECTRAL_CHANNELS
    patch_size: int = PATCH_SIZE
    pool_output_size: tuple[int, int, int] = field(
        default_factory=lambda: (4, 4, 4)
    )
    debug: bool = False

    def __post_init__(self) -> None:
        if self.in_channels != SPECTRAL_CHANNELS:
            raise ValueError(
                f"in_channels must be {SPECTRAL_CHANNELS} (spectral bands "
                f"after preprocessing), got {self.in_channels}."
            )
        if self.patch_size != PATCH_SIZE:
            raise ValueError(
                f"patch_size must be {PATCH_SIZE}, got {self.patch_size}."
            )
        if len(self.pool_output_size) != 3 or any(
            d < 1 for d in self.pool_output_size
        ):
            raise ValueError(
                f"pool_output_size must be a 3-tuple of positive ints, "
                f"got {self.pool_output_size}."
            )

    @property
    def n_tokens(self) -> int:
        """Total number of spatial tokens T = T_d × T_h × T_w."""
        td, th, tw = self.pool_output_size
        return td * th * tw

    @property
    def token_dim(self) -> int:
        """Feature dimensionality per token (fixed at 128 from Block 3)."""
        return BACKBONE_FEATURE_DIM


# ---------------------------------------------------------------------------
# Main backbone
# ---------------------------------------------------------------------------

class SpectralSpatial3DCNN(nn.Module):
    """3D-CNN backbone for joint spectral-spatial feature extraction.

    Treats the hyperspectral channel axis as the volumetric depth dimension
    so that Conv3D kernels simultaneously capture spectral correlations across
    adjacent bands and spatial structure across the 32×32 patch.

    Parameters
    ----------
    config:
        Validated :class:`SpectralSpatial3DCNNConfig` instance.

    Raises
    ------
    ValueError
        If ``config.in_channels != 34`` or ``config.patch_size != 32``.
    ValueError
        On forward pass if ``x.shape[1] != in_channels``
        or ``x.shape[2] != patch_size`` or ``x.shape[3] != patch_size``.

    Properties
    ----------
    token_dim : int
        Feature dimension per token — always 128 (Block 3 output channels).
    n_tokens : int
        Number of tokens T = pool_output_size[0] × [1] × [2].
    output_shape : tuple[int, int]
        ``(n_tokens, token_dim)`` — (T, 128).

    Examples
    --------
    >>> cfg = SpectralSpatial3DCNNConfig()
    >>> model = SpectralSpatial3DCNN(cfg)
    >>> x = torch.randn(8, 34, 32, 32)
    >>> tokens = model(x)
    >>> assert tokens.shape == (8, 64, 128)   # (B, T, token_dim)
    >>> assert model.token_dim == 128
    >>> assert model.n_tokens == 64
    """

    def __init__(self, config: SpectralSpatial3DCNNConfig) -> None:
        super().__init__()
        self.config = config

        # -------------------------------------------------------------------
        # Block 1 — Conv3d(1 → 32) + BN + ReLU + MaxPool3d
        # After MaxPool3d(k=2, s=2): depth ≈ spectral/2, H/2, W/2
        # -------------------------------------------------------------------
        self.block1 = nn.Sequential(
            nn.Conv3d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1,
                bias=False,   # bias redundant with BN
            ),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )

        # -------------------------------------------------------------------
        # Block 2 — Conv3d(32 → 64) + BN + ReLU
        # -------------------------------------------------------------------
        self.block2 = nn.Sequential(
            nn.Conv3d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )

        # -------------------------------------------------------------------
        # Block 3 — Conv3d(64 → 128) + BN + ReLU
        # -------------------------------------------------------------------
        self.block3 = nn.Sequential(
            nn.Conv3d(
                in_channels=64,
                out_channels=BACKBONE_FEATURE_DIM,  # 128
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm3d(BACKBONE_FEATURE_DIM),
            nn.ReLU(inplace=True),
        )

        # -------------------------------------------------------------------
        # Adaptive pooling — output (B, 128, T_d, T_h, T_w)
        # -------------------------------------------------------------------
        self.adaptive_pool = nn.AdaptiveAvgPool3d(
            output_size=config.pool_output_size   # e.g. (4, 4, 4)
        )

        # -------------------------------------------------------------------
        # Weight initialisation — Kaiming normal (He 2015)
        # -------------------------------------------------------------------
        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Apply Kaiming normal initialisation to all Conv3d layers.

        BatchNorm3d layers are initialised with weight=1, bias=0 (PyTorch
        default is already correct, but set explicitly for clarity).
        """
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def token_dim(self) -> int:
        """Feature dimensionality per token (128 from Block 3)."""
        return self.config.token_dim  # BACKBONE_FEATURE_DIM = 128

    @property
    def n_tokens(self) -> int:
        """Number of spatial tokens T = T_d × T_h × T_w."""
        return self.config.n_tokens

    @property
    def output_shape(self) -> tuple[int, int]:
        """``(n_tokens, token_dim)`` — shape of the per-sample token matrix."""
        return (self.n_tokens, self.token_dim)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Extract spectral-spatial token sequences from hyperspectral patches.

        Parameters
        ----------
        x:
            Hyperspectral patch tensor. Shape must be exactly
            ``(B, 34, 32, 32)`` — batch × spectral_channels × H × W.

        Returns
        -------
        Tensor
            Token sequence of shape ``(B, T, 128)`` where
            ``T = pool_output_size[0] × [1] × [2]`` (default 64).
            Compatible with ``nn.TransformerEncoder`` as sequence input.

        Raises
        ------
        ValueError
            If any spatial or spectral dimension deviates from the configured
            values ``(in_channels=34, patch_size=32)``.
        """
        # ------------------------------------------------------------------
        # Input validation — raise, never silently proceed
        # ------------------------------------------------------------------
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4-D input (B, C, H, W), got {x.ndim}-D tensor."
            )
        B, C, H, W = x.shape
        if C != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} spectral channels, "
                f"got {C}. Verify preprocessing output shape."
            )
        if H != self.config.patch_size or W != self.config.patch_size:
            raise ValueError(
                f"Expected spatial patch ({self.config.patch_size}, "
                f"{self.config.patch_size}), got ({H}, {W})."
            )

        if self.config.debug:
            log.debug("Input:        %s  dtype=%s  device=%s", x.shape, x.dtype, x.device)

        # ------------------------------------------------------------------
        # Unsqueeze — treat spectral channels as Conv3D depth dimension
        # (B, 34, 32, 32) → (B, 1, 34, 32, 32)
        # ------------------------------------------------------------------
        x = x.unsqueeze(1)
        # x: (B, 1, C_spectral=34, H=32, W=32)
        assert x.shape == (B, 1, self.config.in_channels, H, W), (
            f"Unsqueeze shape mismatch: expected "
            f"({B}, 1, {self.config.in_channels}, {H}, {W}), got {x.shape}"
        )
        if self.config.debug:
            log.debug("After unsqueeze:  %s", x.shape)

        # ------------------------------------------------------------------
        # Block 1 — Conv3d(1→32) + BN + ReLU + MaxPool3d(k=2, s=2)
        # (B, 1, 34, 32, 32) → (B, 32, 17, 16, 16)
        # MaxPool3d halves all three spatial dims: ⌊34/2⌋=17, 32/2=16, 32/2=16
        # ------------------------------------------------------------------
        x = self.block1(x)
        # x: (B, 32, D1, H1, W1)   D1≈17, H1=W1=16
        if self.config.debug:
            log.debug("After Block 1:    %s", x.shape)

        # ------------------------------------------------------------------
        # Block 2 — Conv3d(32→64) + BN + ReLU
        # (B, 32, 17, 16, 16) → (B, 64, 17, 16, 16)  — spatial unchanged
        # ------------------------------------------------------------------
        x = self.block2(x)
        # x: (B, 64, D1, H1, W1)
        if self.config.debug:
            log.debug("After Block 2:    %s", x.shape)

        # ------------------------------------------------------------------
        # Block 3 — Conv3d(64→128) + BN + ReLU
        # (B, 64, 17, 16, 16) → (B, 128, 17, 16, 16) — spatial unchanged
        # ------------------------------------------------------------------
        x = self.block3(x)
        # x: (B, 128, D1, H1, W1)
        assert x.shape[1] == BACKBONE_FEATURE_DIM, (
            f"Block 3 output channels: expected {BACKBONE_FEATURE_DIM}, "
            f"got {x.shape[1]}"
        )
        if self.config.debug:
            log.debug("After Block 3:    %s", x.shape)

        # ------------------------------------------------------------------
        # Adaptive average pooling
        # (B, 128, D1, H1, W1) → (B, 128, T_d, T_h, T_w)
        # ------------------------------------------------------------------
        x = self.adaptive_pool(x)
        # x: (B, 128, T_d, T_h, T_w)
        T_d, T_h, T_w = self.config.pool_output_size
        assert x.shape == (B, BACKBONE_FEATURE_DIM, T_d, T_h, T_w), (
            f"Adaptive pool shape mismatch: expected "
            f"({B}, {BACKBONE_FEATURE_DIM}, {T_d}, {T_h}, {T_w}), got {x.shape}"
        )
        if self.config.debug:
            log.debug("After AdaptivePool: %s", x.shape)

        # ------------------------------------------------------------------
        # Tokenisation — flatten spatial dims, permute to (B, T, C)
        # (B, 128, T_d, T_h, T_w)
        # → flatten(2):  (B, 128, T)    where T = T_d * T_h * T_w
        # → permute:     (B, T, 128)    sequence-first for Transformer
        # ------------------------------------------------------------------
        T = T_d * T_h * T_w
        x = x.flatten(start_dim=2)          # (B, 128, T)
        x = x.permute(0, 2, 1).contiguous() # (B, T, 128)
        # x: (B, n_tokens, token_dim)

        assert x.shape == (B, T, BACKBONE_FEATURE_DIM), (
            f"Token tensor shape mismatch: expected "
            f"({B}, {T}, {BACKBONE_FEATURE_DIM}), got {x.shape}"
        )
        if self.config.debug:
            log.debug("Output tokens:    %s  (B, T=%d, token_dim=%d)",
                      x.shape, T, BACKBONE_FEATURE_DIM)

        return x   # (B, T, 128)
