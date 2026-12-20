"""Unit tests: JEPA encoder and conditional predictor shapes/masking."""

import pytest
import torch

from prever_bias.models.encoder import JEPAEncoder, MaskedLatentPredictor
from prever_bias.models.predictor import ConditionalPredictor


def _mel(b=2, m=16, t=100):
    return torch.randn(b, m, t)


def test_encoder_shapes_and_finiteness():
    enc = JEPAEncoder(n_mels=16, d_model=32, n_layers=1, n_heads=4, patch_frames=3, n_clusters=8)
    states, anchor = enc(_mel())
    assert states.shape == (2, 100, 32)
    assert anchor.shape == (2, 100, 8)
    assert torch.isfinite(states).all() and torch.isfinite(anchor).all()


def test_encoder_patch_frames_must_be_odd():
    with pytest.raises(ValueError):
        JEPAEncoder(n_mels=16, patch_frames=2)


def test_encoder_rejects_bad_mel_dim():
    enc = JEPAEncoder(n_mels=16, d_model=32)
    with pytest.raises(ValueError):
        enc(torch.randn(16))


def test_encoder_key_padding_mask_finite():
    enc = JEPAEncoder(n_mels=16, d_model=32, n_layers=1, n_heads=4, n_clusters=8)
    mask = torch.zeros(2, 100, dtype=torch.bool)
    mask[:, 90:] = True  # pad last 10 frames of both items
    states, anchor = enc(_mel(), key_padding_mask=mask)
    assert torch.isfinite(states[:, :90, :]).all()


def test_predictor_shape():
    pred = ConditionalPredictor(d_model=32, n_layers=1, n_heads=4, d_hotword=16, max_win=64)
    ctx = torch.randn(1, 50, 32)
    mask = torch.zeros(1, 50, dtype=torch.bool)
    mask[:, 40:] = True
    offsets = torch.arange(8).unsqueeze(0)
    e_h = torch.randn(1, 16)
    e_h = e_h / e_h.norm(dim=-1, keepdim=True)
    out = pred(ctx, mask, offsets, e_h)
    assert out.shape == (1, 8, 32)
    assert torch.isfinite(out).all()


def test_predictor_ignores_masked_context_content():
    """Predictions must not depend on values at masked (window) positions."""
    torch.manual_seed(0)
    pred = ConditionalPredictor(d_model=32, n_layers=1, n_heads=4, d_hotword=16, max_win=64)
    pred.eval()
    ctx = torch.randn(1, 50, 32)
    mask = torch.zeros(1, 50, dtype=torch.bool)
    mask[:, 40:] = True
    offsets = torch.arange(8).unsqueeze(0)
    e_h = torch.randn(1, 16)

    ctx2 = ctx.clone()
    ctx2[0, 40:] = torch.randn(10, 32) * 5.0  # scramble masked region

    with torch.no_grad():
        out1 = pred(ctx, mask, offsets, e_h)
        out2 = pred(ctx2, mask, offsets, e_h)
    assert torch.allclose(out1, out2, atol=1e-4)


def test_predictor_rejects_bad_offsets_dim():
    pred = ConditionalPredictor(d_model=32, n_layers=1, n_heads=4, d_hotword=16)
    with pytest.raises(ValueError):
        pred(torch.randn(1, 10, 32), torch.zeros(1, 10, dtype=torch.bool),
            torch.arange(8), torch.randn(1, 16))


def test_masked_latent_predictor_shape():
    mp = MaskedLatentPredictor(d_model=32, n_layers=1, n_heads=4, max_win=64)
    ctx = torch.randn(2, 60, 32)
    mask = torch.zeros(2, 60, dtype=torch.bool)
    mask[:, 20:30] = True
    offsets = torch.arange(10).unsqueeze(0).expand(2, -1)
    out = mp(ctx, mask, offsets)
    assert out.shape == (2, 10, 32)
    assert torch.isfinite(out).all()