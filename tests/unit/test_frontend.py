"""Unit tests: log-mel front-end."""

import numpy as np
import pytest
import torch

from prever_bias.audio.frontend import LogMelFrontend, mel_filterbank


def test_filterbank_shape_and_nonnegative():
    fb = mel_filterbank(16000, 160, 16)
    assert fb.shape == (16, 81)
    assert float(fb.min()) >= 0.0
    assert float(fb.max()) > 0.0


def test_frontend_shape_and_finiteness(tiny_frontend):
    x = torch.randn(2, 16000)  # 1 s at 16 kHz
    mel = tiny_frontend(x)
    assert mel.shape[0] == 2
    assert mel.shape[1] == 16
    # center=True stft with hop 80 over 16000 samples -> ~201 frames
    assert 195 <= mel.shape[2] <= 205
    assert torch.isfinite(mel).all()


def test_frontend_determinism(tiny_frontend):
    x = torch.randn(1, 8000)
    torch.manual_seed(0)
    a = tiny_frontend(x)
    torch.manual_seed(0)
    b = tiny_frontend(x)
    assert torch.equal(a, b)


def test_frames_seconds_roundtrip(tiny_frontend):
    frames = tiny_frontend.seconds_to_frames(1.0)
    back = tiny_frontend.frames_to_seconds(frames)
    assert abs(back - 1.0) < 0.02


def test_frontend_rejects_1d(tiny_frontend):
    with pytest.raises(ValueError):
        tiny_frontend(torch.randn(16000))