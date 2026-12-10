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
        self.d_model = d_model
        self.n_heads = n_heads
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

    def _prepare_attn_mask(
        self,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Combine causal/custom attention mask and key padding mask without all-masked rows.

        For any query row where all keys are masked (e.g., left-padded prefix positions under
        causal masking), unmask that padded query's own diagonal `(i, i)` so softmax never
        receives an all-`-inf` row. Because `key_padding_mask` still masks padded keys for
        every valid query, valid positions remain strictly invariant to padded tokens.
        """
        if attn_mask is None:
            base_mask = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
                diagonal=1,
            )
        else:
            base_mask = attn_mask.to(device=device)

        if base_mask.dtype != torch.bool and not base_mask.is_floating_point():
            raise TypeError(
                f"attn_mask must be bool or floating-point, got {base_mask.dtype}"
            )

        if key_padding_mask is not None:
            if key_padding_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    "key_padding_mask must have shape "
                    f"({batch_size}, {seq_len}), got {tuple(key_padding_mask.shape)}"
                )
            key_padding_mask = key_padding_mask.to(device=device, dtype=torch.bool)
        elif base_mask.ndim == 2 and base_mask.shape == (seq_len, seq_len):
            if base_mask.dtype == torch.bool:
                if not base_mask.all(dim=-1).any():
                    return base_mask
            elif not torch.isneginf(base_mask).all(dim=-1).any():
                return base_mask.to(dtype=dtype)

        if base_mask.ndim == 2:
            if base_mask.shape != (seq_len, seq_len):
                raise ValueError(
                    f"2D attn_mask must have shape ({seq_len}, {seq_len}), "
                    f"got {tuple(base_mask.shape)}"
                )
            mask_4d = base_mask.view(1, 1, seq_len, seq_len).expand(
                batch_size, self.n_heads, seq_len, seq_len
            )
        elif base_mask.ndim == 3:
            if base_mask.shape == (batch_size, seq_len, seq_len):
                mask_4d = base_mask.unsqueeze(1).expand(
                    batch_size, self.n_heads, seq_len, seq_len
                )
            elif base_mask.shape == (batch_size * self.n_heads, seq_len, seq_len):
                mask_4d = base_mask.view(batch_size, self.n_heads, seq_len, seq_len)
            else:
                raise ValueError(
                    "3D attn_mask must have shape "
                    f"({batch_size}, {seq_len}, {seq_len}) or "
                    f"({batch_size * self.n_heads}, {seq_len}, {seq_len}), "
                    f"got {tuple(base_mask.shape)}"
                )
        elif base_mask.ndim == 4:
            if base_mask.shape != (batch_size, self.n_heads, seq_len, seq_len):
                raise ValueError(
                    "4D attn_mask must have shape "
                    f"({batch_size}, {self.n_heads}, {seq_len}, {seq_len}), "
                    f"got {tuple(base_mask.shape)}"
                )
            mask_4d = base_mask
        else:
            raise ValueError(f"attn_mask must be 2D, 3D, or 4D, got {base_mask.ndim}D")

        eye = torch.eye(seq_len, dtype=torch.bool, device=device).view(
            1, 1, seq_len, seq_len
        )

        if mask_4d.dtype == torch.bool:
            if key_padding_mask is not None:
                mask_4d = mask_4d | key_padding_mask[:, None, None, :]
            all_masked = mask_4d.all(dim=-1, keepdim=True)
            if all_masked.any():
                mask_4d = mask_4d & ~(all_masked & eye)
            return mask_4d.reshape(batch_size * self.n_heads, seq_len, seq_len)

        mask_float = mask_4d.to(dtype=dtype).clone()
        if key_padding_mask is not None:
            mask_float = mask_float.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )
        all_masked = torch.isneginf(mask_float).all(dim=-1, keepdim=True)
        if all_masked.any():
            mask_float = mask_float.masked_fill(all_masked & eye, 0.0)
        return mask_float.reshape(batch_size * self.n_heads, seq_len, seq_len)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        *,
        return_attn_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run pre-LN causal attention + residual FFN."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input [B, T, D], got {tuple(x.shape)}")
        batch_size, seq_len, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}")

        safe_attn_mask = self._prepare_attn_mask(
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            batch_size=batch_size,
            seq_len=seq_len,
            device=x.device,
            dtype=x.dtype,
        )

        normed = self.ln1(x)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            attn_mask=safe_attn_mask,
            key_padding_mask=None,
            need_weights=return_attn_weights,
            average_attn_weights=False,
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights
