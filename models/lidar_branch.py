"""
lidar_branch.py
===============
3D-CNN encoder for LiDAR voxel grids.

Input tensor:   (B, C_lidar, 16, 16, 32)
                — (batch, channels, voxel_h, voxel_w, voxel_d)
                   C_lidar = 4: density | mean_intensity | mean_z | std_z
Output tensor:  (B, output_dim) = (B, 128)

Architecture summary
--------------------
    3D Convolutional stem: Conv3d(C_lidar, base_filters, 3) → BN → GELU
    Residual 3D blocks × num_blocks (with strided downsampling)
    Adaptive 3D Average Pool → (B, filters_final, 1, 1, 1)
    Flatten → Linear projection → output_dim
    Dropout

NOTE: Implementation pending — awaiting module instruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class LiDAREncoderConfig:
    """Configuration for the LiDAR 3D-CNN encoder branch.

    Attributes
    ----------
    in_channels:
        Number of LiDAR voxel channels. Must be 4.
    base_filters:
        Filter count in the first stem layer. Doubled per block.
    num_blocks:
        Number of residual 3D convolutional blocks.
    output_dim:
        Dimensionality of the output descriptor.
    dropout:
        Dropout probability applied before the projection layer.
    """

    in_channels: int = 4
    base_filters: int = 16
    num_blocks: int = 3
    output_dim: int = 128
    dropout: float = 0.3


class LiDAREncoder(nn.Module):
    """3D-CNN encoder for LiDAR voxel feature volumes.

    Parameters
    ----------
    config:
        Validated :class:`LiDAREncoderConfig` instance.

    Raises
    ------
    ValueError
        If ``config.in_channels != 4``.
    AssertionError
        If any intermediate tensor deviates from the expected shape.

    Examples
    --------
    >>> cfg = LiDAREncoderConfig()
    >>> enc = LiDAREncoder(cfg)
    >>> x = torch.randn(8, 4, 16, 16, 32)
    >>> out = enc(x)
    >>> assert out.shape == (8, 128)
    """

    def __init__(self, config: LiDAREncoderConfig) -> None:
        super().__init__()
        if config.in_channels != 4:
            raise ValueError(
                f"LiDAREncoder expects in_channels=4, got {config.in_channels}"
            )
        self.config = config

        # ---- stem -------------------------------------------------------
        self.stem = nn.Sequential(
            nn.Conv3d(config.in_channels, config.base_filters,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(config.base_filters),
            nn.GELU(),
        )

        # ---- residual blocks with progressive downsampling --------------
        blocks = []
        in_f = config.base_filters
        for i in range(config.num_blocks):
            out_f = in_f * 2
            blocks.append(_Res3DBlock(in_f, out_f, stride=2))
            in_f = out_f
        self.blocks = nn.Sequential(*blocks)
        self._final_filters = in_f

        # ---- head -------------------------------------------------------
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.drop = nn.Dropout(config.dropout)
        self.proj = nn.Linear(self._final_filters, config.output_dim)

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the LiDAR 3D-CNN encoder.

        Parameters
        ----------
        x:
            LiDAR voxel tensor of shape ``(B, 4, 16, 16, 32)``.

        Returns
        -------
        Tensor
            Descriptor of shape ``(B, output_dim)`` = ``(B, 128)``.
        """
        assert x.shape[1] == self.config.in_channels, (
            f"Expected {self.config.in_channels} LiDAR channels, got {x.shape[1]}"
        )
        assert x.shape[2:] == torch.Size([16, 16, 32]), (
            f"Expected voxel grid (16,16,32), got {tuple(x.shape[2:])}"
        )

        out = self.stem(x)                          # (B, base_f, 16, 16, 32)
        out = self.blocks(out)                      # (B, final_f, h', w', d')
        out = self.pool(out).flatten(1)             # (B, final_f)
        out = self.drop(out)
        out = self.proj(out)                        # (B, output_dim)
        return out


# ------------------------------------------------------------------ #
# Residual 3D Block                                                    #
# ------------------------------------------------------------------ #

class _Res3DBlock(nn.Module):
    """Pre-activation residual block for 3D voxel feature extraction.

    Parameters
    ----------
    in_channels, out_channels:
        Input / output filter counts.
    stride:
        Stride for the first Conv3d (spatial downsampling).
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm3d(out_channels)
        self.act1  = nn.GELU()
        self.conv2 = nn.Conv3d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm3d(out_channels)
        self.act2  = nn.GELU()

        # Projection shortcut if dimensions change
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = self.shortcut(x)
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act2(out + identity)
        return out
