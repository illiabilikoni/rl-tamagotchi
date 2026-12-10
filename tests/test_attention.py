"""Unit tests for CausalSelfAttentionBlock (Sprint 2 Day 1)."""

from __future__ import annotations

import pytest
import torch

from care_game.models.attention import CausalSelfAttentionBlock


def _make_block() -> CausalSelfAttentionBlock:
    torch.manual_seed(0)
    block = CausalSelfAttentionBlock(d_model=64, n_heads=4, ffn_width=256, dropout=0.0)
    block.eval()
    return block


def test_fast_and_inspection_paths_match() -> None:
    block = _make_block()
    torch.manual_seed(1)
    x = torch.randn(4, 32, 64)
    key_padding_mask = torch.zeros(4, 32, dtype=torch.bool)
    key_padding_mask[0, :31] = True
    key_padding_mask[1, :17] = True
    key_padding_mask[2, :1] = True

    with torch.no_grad():
        out_fast, weights_fast = block(
            x,
            key_padding_mask=key_padding_mask,
            return_attn_weights=False,
        )
        out_inspect, weights_inspect = block(
            x,
            key_padding_mask=key_padding_mask,
            return_attn_weights=True,
        )

    assert weights_fast is None
    assert weights_inspect is not None
    assert weights_inspect.shape == (4, 4, 32, 32)
    assert out_fast.shape == x.shape
    torch.testing.assert_close(out_fast, out_inspect, atol=1e-6, rtol=1e-6)


def test_float_and_bool_causal_masks_match() -> None:
    block = _make_block()
    torch.manual_seed(2)
    x = torch.randn(2, 12, 64)
    kpm = torch.zeros(2, 12, dtype=torch.bool)
    kpm[0, :10] = True

    bool_mask = torch.triu(torch.ones((12, 12), dtype=torch.bool), diagonal=1)
    float_mask = torch.nn.Transformer.generate_square_subsequent_mask(12)

    with torch.no_grad():
        out_default, w_default = block(x, key_padding_mask=kpm, return_attn_weights=True)
        out_bool, w_bool = block(
            x, attn_mask=bool_mask, key_padding_mask=kpm, return_attn_weights=True
        )
        out_float, w_float = block(
            x, attn_mask=float_mask, key_padding_mask=kpm, return_attn_weights=True
        )

    torch.testing.assert_close(out_default, out_bool, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_default, out_float, atol=1e-6, rtol=1e-6)
    assert w_default is not None and w_bool is not None and w_float is not None
    torch.testing.assert_close(w_default, w_bool, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_default, w_float, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("seq_len,valid_count", [(1, 1), (32, 1), (32, 8), (32, 31), (32, 32)])
def test_no_nans_in_forward_weights_or_gradients(seq_len: int, valid_count: int) -> None:
    block = _make_block()
    block.train()
    torch.manual_seed(3)
    x = torch.randn(3, seq_len, 64, requires_grad=True)
    kpm = torch.zeros(3, seq_len, dtype=torch.bool)
    pad_len = seq_len - valid_count
    if pad_len > 0:
        kpm[:, :pad_len] = True

    out_fast, _ = block(x, key_padding_mask=kpm, return_attn_weights=False)
    out_inspect, weights = block(x, key_padding_mask=kpm, return_attn_weights=True)

    assert torch.isfinite(out_fast).all()
    assert torch.isfinite(out_inspect).all()
    assert weights is not None
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(out_fast, out_inspect, atol=1e-6, rtol=1e-6)

    loss = out_fast[:, pad_len:, :].sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for param in block.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_all_padded_row_does_not_produce_nan() -> None:
    block = _make_block()
    x = torch.randn(2, 8, 64)
    kpm = torch.ones(2, 8, dtype=torch.bool)
    with torch.no_grad():
        out, weights = block(x, key_padding_mask=kpm, return_attn_weights=True)
    assert torch.isfinite(out).all()
    assert weights is not None
    assert torch.isfinite(weights).all()


def test_causality_future_tokens_do_not_affect_past() -> None:
    block = _make_block()
    torch.manual_seed(4)
    x_a = torch.randn(2, 16, 64)
    x_b = x_a.clone()
    cutoff = 9
    x_b[:, cutoff + 1 :, :] = torch.randn(2, 16 - (cutoff + 1), 64) * 5.0

    kpm = torch.zeros(2, 16, dtype=torch.bool)
    kpm[0, :4] = True

    with torch.no_grad():
        out_a, weights_a = block(x_a, key_padding_mask=kpm, return_attn_weights=True)
        out_b, _ = block(x_b, key_padding_mask=kpm, return_attn_weights=False)

    torch.testing.assert_close(
        out_a[:, : cutoff + 1, :],
        out_b[:, : cutoff + 1, :],
        atol=1e-6,
        rtol=1e-6,
    )
    assert weights_a is not None
    future_mask = torch.triu(torch.ones((16, 16), dtype=torch.bool), diagonal=1)
    assert torch.all(weights_a[:, :, future_mask] == 0.0)


def test_left_padding_does_not_leak_into_valid_positions() -> None:
    block = _make_block()
    torch.manual_seed(5)
    x_a = torch.randn(2, 32, 64)
    x_b = x_a.clone()
    x_b[0, :20, :] = torch.randn(20, 64) * 10.0
    x_b[1, :5, :] = torch.randn(5, 64) * 10.0

    kpm = torch.zeros(2, 32, dtype=torch.bool)
    kpm[0, :20] = True
    kpm[1, :5] = True

    with torch.no_grad():
        out_a, weights_a = block(x_a, key_padding_mask=kpm, return_attn_weights=True)
        out_b, _ = block(x_b, key_padding_mask=kpm, return_attn_weights=False)

    torch.testing.assert_close(out_a[0, 20:], out_b[0, 20:], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_a[1, 5:], out_b[1, 5:], atol=1e-6, rtol=1e-6)
    assert weights_a is not None
    assert torch.all(weights_a[0, :, 20:, :20] == 0.0)
    assert torch.all(weights_a[1, :, 5:, :5] == 0.0)
    torch.testing.assert_close(weights_a.sum(dim=-1), torch.ones(2, 4, 32), atol=1e-6, rtol=1e-6)


def test_invalid_shapes_and_dtypes_raise() -> None:
    block = _make_block()
    with pytest.raises(ValueError, match="3D input"):
        block(torch.randn(8, 64))
    with pytest.raises(ValueError, match="d_model=64"):
        block(torch.randn(2, 8, 32))
    with pytest.raises(ValueError, match="key_padding_mask"):
        block(torch.randn(2, 8, 64), key_padding_mask=torch.zeros(2, 7, dtype=torch.bool))
    with pytest.raises(TypeError, match="bool or floating-point"):
        block(torch.randn(2, 8, 64), attn_mask=torch.zeros(8, 8, dtype=torch.int64))
