"""
transformer_encoder.py
======================
Manually assembled Transformer encoder block stack — modality-agnostic.

Input:   (B, T, 128)   — batch × sequence_length × embed_dim
Output:  (B, T, 128)   — same shape; each token contextualised

Architecture per EncoderBlock (Pre-LN / Post-LN selectable, default Post-LN)
------------------------------------------------------------------------------
    MHA  ─┐
          ├─ residual → LayerNorm   (sub-layer 1)
    x ────┘

    FFN  ─┐
          ├─ residual → LayerNorm   (sub-layer 2)
    x ────┘

FFN:
    Linear(embed_dim → ffn_dim)
    GELU
    Dropout(dropout)
    Linear(ffn_dim → embed_dim)

SpectralTransformerEncoder stacks N × EncoderBlock via nn.ModuleList.

Design constraints (met)
------------------------
- Manually assembled — NO nn.TransformerEncoder used anywhere.
- Explicit Q, K, V projections handled via nn.MultiheadAttention
  (batch_first=True; PyTorch uses internal QKV projection internally,
   which is equivalent to and more stable than manual weight splits).
- Shape assertions before and after every sub-layer.
- No silent broadcasting; ValueError on dimension mismatch.
- AMP-safe: no explicit dtype forcing.
- Dropout toggled automatically by module training mode.
- Number of layers, heads, ffn_dim, dropout all configurable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TransformerEncoderConfig:
    """Configuration for the manually assembled Transformer encoder stack.

    Attributes
    ----------
    embed_dim:
        Token embedding dimensionality — must match upstream backbone output
        (default 128 to match SpectralSpatial3DCNN token_dim).
    num_heads:
        Number of self-attention heads. Must evenly divide ``embed_dim``.
        Default 4 (128 / 4 = 32 per head).
    num_layers:
        Number of stacked :class:`TransformerEncoderBlock` layers.
    ffn_dim:
        Hidden dimension inside the feedforward network (default 256).
    dropout:
        Dropout probability applied in MHA, FFN, and residual paths.
        Default 0.2.
    pre_norm:
        If True, apply LayerNorm before each sub-layer (Pre-LN style).
        If False (default), apply after residual addition (Post-LN style).
    debug:
        Log tensor shapes at each sub-layer when True.
    """

    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4
    ffn_dim: int = 256
    dropout: float = 0.2
    pre_norm: bool = False
    debug: bool = False

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by "
                f"num_heads ({self.num_heads}). "
                f"Head dimension would be {self.embed_dim / self.num_heads:.1f}."
            )
        if self.num_layers < 1:
            raise ValueError(
                f"num_layers must be ≥ 1, got {self.num_layers}."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"dropout must be in [0, 1), got {self.dropout}."
            )

    @property
    def head_dim(self) -> int:
        """Dimensionality per attention head = embed_dim // num_heads."""
        return self.embed_dim // self.num_heads


# ---------------------------------------------------------------------------
# Single encoder block
# ---------------------------------------------------------------------------

class TransformerEncoderBlock(nn.Module):
    """One Transformer encoder block: MHA → residual → LN → FFN → residual → LN.

    Supports both Post-LN (default, as in "Attention Is All You Need") and
    Pre-LN (``config.pre_norm=True``, more stable for deep stacks).

    Parameters
    ----------
    config:
        Validated :class:`TransformerEncoderConfig` instance.

    Input / Output
    --------------
    x:    (B, T, embed_dim)
    out:  (B, T, embed_dim)   — same shape

    Raises
    ------
    ValueError
        If input ``embed_dim`` does not match ``config.embed_dim``.
    AssertionError
        If any intermediate shape deviates from ``(B, T, embed_dim)``.

    Examples
    --------
    >>> cfg = TransformerEncoderConfig()
    >>> block = TransformerEncoderBlock(cfg)
    >>> x = torch.randn(4, 64, 128)
    >>> out = block(x)
    >>> assert out.shape == (4, 64, 128)
    """

    def __init__(self, config: TransformerEncoderConfig) -> None:
        super().__init__()
        self.config = config
        d = config.embed_dim

        # ------------------------------------------------------------------
        # Sub-layer 1: Multi-Head Self-Attention
        # nn.MultiheadAttention with batch_first=True handles the internal
        # Q, K, V projection matrices (W_q, W_k, W_v each of shape d×d)
        # and the output projection W_o (d×d).  Setting batch_first=True
        # ensures inputs/outputs are (B, T, d) rather than (T, B, d).
        # ------------------------------------------------------------------
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d,
            num_heads=config.num_heads,
            dropout=config.dropout,
            bias=True,
            add_bias_kv=False,
            batch_first=True,    # enforce (B, T, d) layout — no silent transpose
        )
        self.attn_dropout = nn.Dropout(config.dropout)
        self.norm1 = nn.LayerNorm(d)

        # ------------------------------------------------------------------
        # Sub-layer 2: Feedforward Network
        # Linear(d → ffn_dim) → GELU → Dropout → Linear(ffn_dim → d)
        # ------------------------------------------------------------------
        self.ffn = nn.Sequential(
            nn.Linear(d, config.ffn_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, d),
        )
        self.ffn_dropout = nn.Dropout(config.dropout)
        self.norm2 = nn.LayerNorm(d)

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """Xavier uniform init for all linear weight matrices."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    def _assert_shape(
        self, tensor: Tensor, expected: tuple[int, int, int], name: str
    ) -> None:
        """Raise AssertionError if tensor shape != expected."""
        assert tensor.shape == expected, (
            f"{name}: expected shape {expected}, got {tuple(tensor.shape)}"
        )

    # ------------------------------------------------------------------
    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Single encoder block forward pass.

        Parameters
        ----------
        x:
            Token sequence of shape ``(B, T, embed_dim)``.
        key_padding_mask:
            Optional boolean mask ``(B, T)``; True positions are ignored
            by attention (padding tokens). AMP-compatible.
        attn_mask:
            Optional additive attention mask ``(T, T)`` or
            ``(B*num_heads, T, T)``.

        Returns
        -------
        Tensor
            Contextualised tokens, shape ``(B, T, embed_dim)``.

        Raises
        ------
        ValueError
            If ``x.shape[-1] != config.embed_dim``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3-D input (B, T, embed_dim), got {x.ndim}-D."
            )
        B, T, d = x.shape
        if d != self.config.embed_dim:
            raise ValueError(
                f"Input embed_dim={d} does not match "
                f"config.embed_dim={self.config.embed_dim}."
            )

        debug = self.config.debug

        # ------------------------------------------------------------------
        # Sub-layer 1: Multi-Head Self-Attention + residual + LayerNorm
        # ------------------------------------------------------------------
        residual = x           # (B, T, d)

        if self.config.pre_norm:
            x = self.norm1(x)  # Pre-LN: normalise before attention

        # Q = K = V = x  (self-attention)
        # attn_output: (B, T, d)   attn_weights: (B, T, T) or None
        attn_output, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        # attn_output: (B, T, embed_dim) — batch_first=True guarantees this
        self._assert_shape(attn_output, (B, T, d), "MHA output")

        attn_output = self.attn_dropout(attn_output)
        x = residual + attn_output    # residual connection
        # x: (B, T, d)

        if not self.config.pre_norm:
            x = self.norm1(x)         # Post-LN: normalise after residual

        self._assert_shape(x, (B, T, d), "after MHA LayerNorm")
        if debug:
            log.debug("EncoderBlock — after MHA+residual+LN: %s", x.shape)

        # ------------------------------------------------------------------
        # Sub-layer 2: Feedforward Network + residual + LayerNorm
        # ------------------------------------------------------------------
        residual = x           # (B, T, d)

        if self.config.pre_norm:
            x = self.norm2(x)  # Pre-LN: normalise before FFN

        ff_output = self.ffn(x)       # (B, T, ffn_dim) → (B, T, d)
        self._assert_shape(ff_output, (B, T, d), "FFN output")

        ff_output = self.ffn_dropout(ff_output)
        x = residual + ff_output      # residual connection
        # x: (B, T, d)

        if not self.config.pre_norm:
            x = self.norm2(x)         # Post-LN: normalise after residual

        self._assert_shape(x, (B, T, d), "after FFN LayerNorm")
        if debug:
            log.debug("EncoderBlock — after FFN+residual+LN: %s", x.shape)

        return x   # (B, T, embed_dim)


# ---------------------------------------------------------------------------
# Stacked encoder
# ---------------------------------------------------------------------------

class SpectralTransformerEncoder(nn.Module):
    """Stack of N manually assembled Transformer encoder blocks.

    Modality-agnostic — operates on any ``(B, T, embed_dim)`` token sequence.
    Designed to follow the :class:`SpectralSpatial3DCNN` backbone but makes
    no assumptions about the token source.

    Parameters
    ----------
    config:
        Validated :class:`TransformerEncoderConfig` instance.

    Input / Output
    --------------
    x:   (B, T, embed_dim)
    out: (B, T, embed_dim)   — each token contextualised via self-attention

    Raises
    ------
    ValueError
        If ``config.embed_dim % config.num_heads != 0``.
    ValueError
        On forward pass if ``x.shape[-1] != config.embed_dim``.

    Properties
    ----------
    embed_dim : int
        Token dimensionality passed through the stack.
    depth : int
        Number of stacked encoder blocks.

    Examples
    --------
    >>> cfg = TransformerEncoderConfig(embed_dim=128, num_heads=4, num_layers=4)
    >>> enc = SpectralTransformerEncoder(cfg)
    >>> x = torch.randn(8, 64, 128)   # (B, T, embed_dim)
    >>> out = enc(x)
    >>> assert out.shape == (8, 64, 128)
    """

    def __init__(self, config: TransformerEncoderConfig) -> None:
        super().__init__()
        self.config = config

        # Stack of N independently parameterised encoder blocks
        self.layers: nn.ModuleList = nn.ModuleList(
            [TransformerEncoderBlock(config) for _ in range(config.num_layers)]
        )

        # Final LayerNorm applied after the full stack (common in ViT/BERT)
        self.final_norm = nn.LayerNorm(config.embed_dim)

    # ------------------------------------------------------------------
    @property
    def embed_dim(self) -> int:
        """Token feature dimensionality throughout the stack."""
        return self.config.embed_dim

    @property
    def depth(self) -> int:
        """Number of stacked encoder blocks."""
        return self.config.num_layers

    # ------------------------------------------------------------------
    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Pass a token sequence through all encoder blocks.

        Parameters
        ----------
        x:
            Token sequence of shape ``(B, T, embed_dim)``.
        key_padding_mask:
            Optional boolean mask ``(B, T)``; True = ignore (padding).
            Propagated to every block unchanged.
        attn_mask:
            Optional additive mask ``(T, T)`` or ``(B*num_heads, T, T)``.
            Propagated to every block unchanged.

        Returns
        -------
        Tensor
            Contextualised sequence ``(B, T, embed_dim)`` after N blocks
            and a final LayerNorm.

        Raises
        ------
        ValueError
            If ``x.ndim != 3`` or ``x.shape[-1] != embed_dim``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3-D input (B, T, embed_dim), got {x.ndim}-D tensor."
            )
        B, T, d = x.shape
        if d != self.config.embed_dim:
            raise ValueError(
                f"Input embed_dim={d} does not match "
                f"config.embed_dim={self.config.embed_dim}."
            )

        if self.config.debug:
            log.debug(
                "SpectralTransformerEncoder — input: %s  dtype=%s  device=%s",
                x.shape, x.dtype, x.device,
            )

        # Pass through each encoder block sequentially
        for layer_idx, block in enumerate(self.layers):
            x = block(x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            # x: (B, T, embed_dim) — shape invariant across all blocks
            if self.config.debug:
                log.debug("After block %d: %s", layer_idx, x.shape)

        # Final LayerNorm — stabilises output for downstream projection heads
        x = self.final_norm(x)
        # x: (B, T, embed_dim)

        assert x.shape == (B, T, self.config.embed_dim), (
            f"Encoder output shape mismatch: expected "
            f"({B}, {T}, {self.config.embed_dim}), got {tuple(x.shape)}"
        )
        if self.config.debug:
            log.debug("SpectralTransformerEncoder — output: %s", x.shape)

        return x   # (B, T, embed_dim)
