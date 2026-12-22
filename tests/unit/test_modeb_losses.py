"""Unit tests: Phase-1 Mode B improvements (phoneme-aligned residual,
label-aware margin, discriminative-head BCE, negative span sampling)."""

import numpy as np
import pytest
import torch

from prever_bias.data.insertion import sample_negative_span_s
from prever_bias.training.losses import (
    margin_loss,
    phoneme_aligned_residual,
    verifier_loss,
    window_residual,
)


# ---------------------------------------------------------------------------
# phoneme_aligned_residual (improvement 1a)
# ---------------------------------------------------------------------------


def test_phoneme_aligned_residual_shape_and_range():
    torch.manual_seed(0)
    pred = torch.randn(3, 8, 16)
    target = torch.randn(3, 8, 16)
    r = phoneme_aligned_residual(pred, target, [2, 4, 8], mode="max")
    assert r.shape == (3,)
    assert torch.isfinite(r).all()
    assert float(r.min()) >= -1e-6  # 1 - cos >= 0 up to fp error


def test_phoneme_aligned_residual_max_concentrates_localized_mismatch():
    # One anti-correlated frame out of 8, two phonemes -> 4-frame segments.
    # Whole-window mean dilutes it (0.25); per-phoneme max pooling keeps the
    # mismatched segment's residual (0.5).
    torch.manual_seed(1)
    target = torch.randn(1, 8, 16)
    pred = target.clone()
    pred[0, 7] = -target[0, 7]  # cos = -1 -> residual 2 at frame 7 only
    r_max = phoneme_aligned_residual(pred, target, [2], mode="max")
    r_mean_win = window_residual(pred, target)
    assert float(r_max[0]) == pytest.approx(0.5, abs=1e-4)
    assert float(r_mean_win[0]) == pytest.approx(0.25, abs=1e-4)
    assert float(r_max[0]) > float(r_mean_win[0])


def test_phoneme_aligned_residual_mean_mode_matches_window_mean():
    torch.manual_seed(2)
    pred = torch.randn(2, 6, 8)
    target = torch.randn(2, 6, 8)
    r_seg = phoneme_aligned_residual(pred, target, [3, 2], mode="mean")
    r_win = window_residual(pred, target)
    assert torch.allclose(r_seg, r_win, atol=1e-5)


def test_phoneme_aligned_residual_topk_between_mean_and_max():
    torch.manual_seed(3)
    pred = torch.randn(1, 8, 8)
    target = torch.randn(1, 8, 8)
    counts = [4]
    r_max = phoneme_aligned_residual(pred, target, counts, mode="max")
    r_topk = phoneme_aligned_residual(pred, target, counts, mode="topk")
    r_mean = phoneme_aligned_residual(pred, target, counts, mode="mean")
    assert float(r_mean[0]) <= float(r_topk[0]) + 1e-6
    assert float(r_topk[0]) <= float(r_max[0]) + 1e-6


def test_phoneme_aligned_residual_fallback_when_counts_exceed_w():
    torch.manual_seed(4)
    pred = torch.randn(1, 4, 8)
    target = torch.randn(1, 4, 8)
    r = phoneme_aligned_residual(pred, target, [10], mode="max")
    assert torch.allclose(r, window_residual(pred, target), atol=1e-6)


def test_phoneme_aligned_residual_zero_when_identical():
    x = torch.randn(2, 6, 8)
    r = phoneme_aligned_residual(x, x, [2, 3], mode="max")
    assert float(r.abs().max()) < 1e-5


def test_phoneme_aligned_residual_shape_guards():
    pred = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    with pytest.raises(ValueError):
        phoneme_aligned_residual(pred, torch.randn(2, 5, 8), [2, 2])
    with pytest.raises(ValueError):
        phoneme_aligned_residual(pred, target, [2])  # wrong batch length
    with pytest.raises(ValueError):
        phoneme_aligned_residual(pred, target, [2, 2], mode="bogus")


def test_phoneme_aligned_residual_gradient_flows():
    pred = torch.randn(1, 4, 8, requires_grad=True)
    target = torch.randn(1, 4, 8)
    phoneme_aligned_residual(pred, target, [2], mode="max").sum().backward()
    assert pred.grad is not None and float(pred.grad.abs().sum()) > 0.0


# ---------------------------------------------------------------------------
# verifier_loss: label-aware margin + discriminative BCE (improvements 1b/P1a)
# ---------------------------------------------------------------------------


def test_verifier_loss_margin_labelaware_direction():
    pred = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    labels = torch.tensor([1.0, 0.0])
    # positives high / negatives low -> zero margin loss
    s_ok = torch.tensor([2.0, -2.0])
    _, parts_ok = verifier_loss(pred, target, s_ok, lam_m=0.5, margin=0.5,
                                presence_labels=labels)
    assert parts_ok["l_margin"] == pytest.approx(0.0, abs=1e-6)
    # flipped -> both items violate the hinge by margin + |s|
    s_bad = torch.tensor([-2.0, 2.0])
    _, parts_bad = verifier_loss(pred, target, s_bad, lam_m=0.5, margin=0.5,
                                 presence_labels=labels)
    assert parts_bad["l_margin"] == pytest.approx(2.5, abs=1e-5)


def test_verifier_loss_margin_default_unchanged_without_labels():
    pred = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    s = torch.tensor([0.1, 0.2])
    _, parts = verifier_loss(pred, target, s, lam_m=0.5, margin=0.5)
    # historical behaviour: all items pushed toward s >= +margin
    assert parts["l_margin"] == pytest.approx(float(margin_loss(s, 0.5)), abs=1e-6)


def test_verifier_loss_disc_bce_term():
    pred = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    s = torch.tensor([0.5, -0.5])
    labels = torch.tensor([1.0, 0.0])
    logit = torch.tensor([10.0, -10.0])  # perfectly aligned -> BCE ~ 0
    total, parts = verifier_loss(
        pred, target, s, lam_m=0.5, margin=0.5,
        presence_labels=labels, disc_logit=logit, lam_disc=1.0,
    )
    assert "l_disc" in parts
    assert parts["l_disc"] < 0.01
    assert torch.isfinite(total)
    # lam_disc = 0 disables the term
    _, parts0 = verifier_loss(
        pred, target, s, lam_m=0.5, margin=0.5,
        presence_labels=labels, disc_logit=logit, lam_disc=0.0,
    )
    assert "l_disc" not in parts0


def test_verifier_loss_disc_requires_labels():
    pred = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    _, parts = verifier_loss(
        pred, target, torch.tensor([0.5, -0.5]),
        disc_logit=torch.tensor([1.0, -1.0]), lam_disc=1.0,  # no labels
    )
    assert "l_disc" not in parts


# ---------------------------------------------------------------------------
# sample_negative_span_s (P1a negative candidate-window construction)
# ---------------------------------------------------------------------------


def _stub_g2p(word: str) -> list[str]:
    return [f"p{ord(c) % 64:02d}" for c in word]


def test_negative_span_deterministic_and_fits():
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    n_samples = 64000  # 4 s @ 16 kHz -> ~400 frames at hop 160
    hop, sr = 160, 16000
    s_a = sample_negative_span_s(n_samples, "kato", _stub_g2p, hop=hop,
                                 sample_rate=sr, rng=rng_a)
    s_b = sample_negative_span_s(n_samples, "kato", _stub_g2p, hop=hop,
                                 sample_rate=sr, rng=rng_b)
    assert s_a == s_b  # deterministic given the seed
    start_s, end_s = s_a
    assert start_s >= 0.0
    assert end_s > start_s
    n_frames = n_samples // hop
    # window fits inside the utterance (seconds <-> frames roundtrip)
    assert end_s * sr / hop <= n_frames + 1
    # 4 phonemes x 60-80 ms -> 24-32 frames -> 0.24-0.32 s
    assert 0.2 <= (end_s - start_s) <= 0.4


def test_negative_span_clamps_short_utterance():
    # utterance shorter than the estimated window: window clamps to fit
    s_s, e_s = sample_negative_span_s(1600, "katoromi", _stub_g2p,
                                      hop=160, sample_rate=16000,
                                      rng=np.random.default_rng(0))
    assert s_s >= 0.0 and e_s > s_s
    assert e_s * 16000 / 160 <= 1600 // 160 + 1