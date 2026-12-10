"""Pre-LN causal self-attention block around nn.MultiheadAttention (PRD Section 10)."""

from __future__ import annotations

import torch
import torch.nn as nn


class CausalSelfAttentionBlock(nn.Module):
    """Single pre-LN causal transformer block with QKV self-attention.

    Architecture (PRD Section 10):
    - d_model=64, n_heads=4 (d_head=16), GELU FFN width=256, dropout=0.0
    - Training path: need_weights=False
    - Inspection path: need_weights=True, average_attn_weights=False
      returning attention weights of shape [batch, head, query_pos, key_pos].
    - Must handle causal + left-padding masks without NaNs on padded/short histories.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        ffn_width: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_width),
            nn.GELU(),
            nn.Linear(ffn_width, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        *,
        return_attn_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run pre-LN causal attention + residual FFN."""
        raise NotImplementedError("Implement causal attention forward and NaN-safe masking.")
