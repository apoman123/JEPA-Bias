"""Unit tests: verifier losses and window/masking utilities."""

import numpy as np
import pytest
import torch

from prever_bias.training.losses import (
    anchor_kl_loss,
    anchor_weight_schedule,
    margin_loss,
    prediction_loss,
    verifier_loss,
    window_residual,
)
from prever_bias.training.masking import (
    apply_window_mask,
    estimate_window_frames,
    residual_normalize,
    sample_control_windows,
    window_key_mask,
    window_offsets,
)


def test_prediction_loss_zero_when_equal():
    x = torch.randn(2, 5, 8)
    assert float(prediction_loss(x, x)) == 0.0


def test_prediction_loss_shape_guard():
    with pytest.raises(ValueError):
        prediction_loss(torch.randn(2, 5, 8), torch.randn(2, 6, 8))


def test_window_residual_range():
    pred = torch.randn(3, 7, 16)
    target = torch.randn(3, 7, 16)
    r = window_residual(pred, target)
    assert r.shape == (3,)
    assert float(r.min()) >= -1e-6  # 1 - cos >= 0 up to fp error
    # identical inputs -> zero residual
    assert float(window_residual(target, target).max()) < 1e-5


def test_margin_loss():
    s_low = torch.tensor([0.1, 0.2])
    s_high = torch.tensor([0.9, 1.0])
    assert float(margin_loss(s_low, 0.5)) > 0
    assert float(margin_loss(s_high, 0.5)) == 0.0


def test_anchor_kl_zero_when_calibrated():
    q = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    logits = torch.log(q)
    assert float(anchor_kl_loss(logits, q)) < 1e-5


def test_anchor_kl_positive_when_miscalibrated():
    q = torch.tensor([[0.7, 0.2, 0.1]])
    logits = torch.tensor([[0.0, 0.0, 0.0]])  # uniform prediction
    assert float(anchor_kl_loss(logits, q)) > 0.1


def test_anchor_schedule_endpoints():
    assert anchor_weight_schedule(0, 100, 1.0, 0.1, 0.3) == pytest.approx(1.0)
    assert anchor_weight_schedule(99, 100, 1.0, 0.1, 0.3) == pytest.approx(0.1)
    mid = anchor_weight_schedule(15, 100, 1.0, 0.1, 0.3)  # halfway through decay
    assert 0.1 < mid < 1.0
    assert anchor_weight_schedule(50, 100, 1.0, 0.1, 0.3) == pytest.approx(0.1)


def test_verifier_loss_parts():
    pred = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    s = torch.tensor([0.8, -0.2])
    total, parts = verifier_loss(pred, target, s, lam_m=0.5, margin=0.5)
    assert "total" in parts and "l_pred" in parts and "l_margin" in parts
    assert torch.isfinite(total)
    assert "l_anchor" not in parts  # no anchor inputs


def test_estimate_window_frames_midpoint():
    # 3 phonemes x 70 ms midpoint, hop 80 @ 16 kHz -> 210 ms -> 42 frames
    frames = estimate_window_frames(3, hop=80, sample_rate=16000, ms_per_phoneme=(60.0, 80.0))
    assert frames == 42


def test_estimate_window_frames_jitter_bounds():
    rng = np.random.default_rng(0)
    for _ in range(50):
        f = estimate_window_frames(
            3, hop=80, sample_rate=16000, ms_per_phoneme=(60.0, 80.0), jitter=0.3, rng=rng
        )
        # 3 phonemes: ms in [126, 312] after compounded jitter -> frames in [25, 63]
        assert 24 <= f <= 64


def test_estimate_window_frames_rejects_zero():
    with pytest.raises(ValueError):
        estimate_window_frames(0)


def test_sample_control_windows_no_overlap():
    rng = np.random.default_rng(1)
    cand = [(50, 60)]
    controls = sample_control_windows(200, cand, k=5, win_len=10, rng=rng)
    assert len(controls) == 5
    for s, e in controls:
        assert 0 <= s < e <= 200
        assert e <= 50 or s >= 60  # no overlap with candidate


def test_sample_control_windows_short_audio():
    assert sample_control_windows(5, [(0, 2)], k=3, win_len=10) == []


def test_apply_window_mask():
    mel = torch.ones(1, 4, 20)
    masked = apply_window_mask(mel, [[(5, 10)]])
    assert float(masked[0, :, 5:10].abs().sum()) == 0.0
    assert float(masked[0, :, :5].sum()) == 20.0  # untouched frames remain
    assert float(mel[0, :, 5:10].sum()) == 20.0  # input unchanged


def test_apply_window_mask_length_guard():
    with pytest.raises(ValueError):
        apply_window_mask(torch.ones(2, 4, 10), [[(0, 1)]])


def test_window_key_mask():
    m = window_key_mask(10, [(2, 5)])
    assert m.dtype == torch.bool
    assert not m[:2].any() and m[2:5].all() and not m[5:].any()


def test_window_offsets():
    o = window_offsets(6)
    assert o.tolist() == [0, 1, 2, 3, 4, 5]


def test_residual_normalize_known_case():
    r_cand = torch.tensor([5.0])
    r_ctrl = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    med, std = 2.5, float(np.std([1.0, 2.0, 3.0, 4.0]))
    out = residual_normalize(r_cand, r_ctrl)
    assert float(out[0]) == pytest.approx((5.0 - med) / std, rel=1e-4)


def test_residual_normalize_std_floor_fallback():
    r_cand = torch.tensor([3.0])
    r_ctrl = torch.tensor([[2.0, 2.0, 2.0, 2.0]])  # degenerate spread
    out = residual_normalize(r_cand, r_ctrl, std_floor=1e-3)
    assert float(out[0]) == pytest.approx(1.0)  # centering only


def test_residual_normalize_shape_guard():
    with pytest.raises(ValueError):
        residual_normalize(torch.tensor([1.0]), torch.tensor([1.0, 2.0]))


def test_residual_normalize_clip():
    # tiny-but-above-floor control std must not explode the z-score
    r_cand = torch.tensor([100.0])
    r_ctrl = torch.tensor([[1.0, 1.001, 1.002, 1.003]])
    out = residual_normalize(r_cand, r_ctrl, z_clip=3.0)
    assert abs(float(out[0])) <= 3.0
    # clipping disabled keeps the (huge) raw z
    out_raw = residual_normalize(r_cand, r_ctrl, z_clip=None)
    assert float(out_raw[0]) > 3.0