"""Unit tests: resampling, speed perturbation, energy VAD."""

import numpy as np

from prever_bias.audio.resample import resample, speed_perturb
from prever_bias.audio.vad import frame_energy, segment, speech_mask
from prever_bias.data.synthetic import make_speech_like_bursts


def test_resample_halves_length():
    x = np.random.default_rng(0).normal(size=16000).astype(np.float32)
    y = resample(x, 16000, 8000)
    assert abs(len(y) - 8000) <= 2


def test_resample_identity():
    x = np.random.default_rng(1).normal(size=1000).astype(np.float32)
    y = resample(x, 16000, 16000)
    assert np.allclose(y, x)


def test_speed_perturb_faster_is_shorter():
    x = np.random.default_rng(2).normal(size=16000).astype(np.float32)
    y = speed_perturb(x, 2.0)
    assert abs(len(y) - 8000) <= 2


def test_speed_perturb_identity():
    x = np.ones(500, dtype=np.float32)
    y = speed_perturb(x, 1.0)
    assert np.allclose(y, x)


def test_frame_energy_positive():
    x = make_speech_like_bursts(1.0)
    e = frame_energy(x, 16000)
    assert len(e) > 0
    assert float(e.min()) >= 0.0


def test_speech_mask_separates_burst():
    x = make_speech_like_bursts(3.0, burst_spec=[(1.0, 2.0)])
    e = frame_energy(x, 16000, hop_ms=10.0)
    mask = speech_mask(e)
    # burst frames (100-200) should be speech; early silence frames not
    assert mask[120:180].mean() > 0.9
    assert mask[10:40].mean() < 0.2


def test_segment_detects_burst_region():
    x = make_speech_like_bursts(3.0, burst_spec=[(1.0, 2.0)])
    segs = segment(x, 16000, min_s=0.3, max_s=10.0)
    assert len(segs) >= 1
    s, e = segs[0]
    # detected region should overlap the true burst [1.0, 2.0]
    assert e > 1.0 - 0.3 and s < 2.0 + 0.3


def test_segment_silence_empty():
    rng = np.random.default_rng(3)
    x = (0.001 * rng.normal(size=16000)).astype(np.float32)
    # explicit high threshold: everything is below it
    assert segment(x, 16000, min_s=0.3, threshold=1.0) == []