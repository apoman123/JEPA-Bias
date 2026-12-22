"""Integration tests: TTS insertion pipeline mechanics (synthetic backend)."""

import numpy as np
import torch

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.data.insertion import (
    InsertionPipeline,
    SyntheticTTSBackend,
    make_synthetic_hotwords,
)
from prever_bias.data.synthetic import make_synthetic_background


def _pipeline(seed=0):
    return InsertionPipeline(sample_rate=16000, rng=np.random.default_rng(seed))


def test_backend_deterministic():
    backend = SyntheticTTSBackend(sample_rate=16000)
    a = backend.synthesize("kato")
    b = backend.synthesize("kato")
    assert np.array_equal(a, b)
    assert len(a) == 4 * int(16000 * 0.12)


def test_insert_changes_audio_and_preserves_length(bg_2s):
    backend = SyntheticTTSBackend(sample_rate=16000)
    pipe = _pipeline(seed=1)
    res = pipe.insert(bg_2s, "kato", backend, position_s=0.5)
    assert len(res.audio) == len(bg_2s)  # word fits, no padding
    start = int(0.5 * 16000)
    region = res.audio[start : start + int(0.3 * 16000)]
    base = bg_2s[start : start + int(0.3 * 16000)]
    assert not np.allclose(region, base)
    occ = res.occurrences[0]
    assert occ.kind == "pos" and occ.word == "kato"
    assert abs(occ.start_s - 0.5) < 1e-6


def test_snr_scale_hits_target():
    bg = (0.1 * np.ones(16000, dtype=np.float32))  # constant background
    word = (0.5 * np.sin(np.arange(8000) * 0.05)).astype(np.float32)
    gain = InsertionPipeline._snr_scale(bg, word, 0, snr_db=10.0)
    scaled = word * gain
    p_bg = float(np.mean(bg.astype(np.float64) ** 2))
    p_word = float(np.mean(scaled.astype(np.float64) ** 2))
    # Standard SNR convention: signal (word) over noise (background). The
    # Phase-1 fix made _snr_scale multiplicative (word LOUDER at positive
    # snr_db), so the ratio is p_word / p_bg -- not the old inverted p_bg/p_word
    # that encoded the division bug.
    snr = 10.0 * np.log10(p_word / p_bg)
    assert abs(snr - 10.0) < 0.5


def test_insert_utterance_nm_disjoint_from_pos(bg_2s):
    backend = SyntheticTTSBackend(sample_rate=16000)
    pipe = _pipeline(seed=2)
    res = pipe.insert_utterance(bg_2s, "katoromi", "tuseni", backend)
    pos = next(o for o in res.occurrences if o.kind == "pos")
    nm = next(o for o in res.occurrences if o.kind == "near_miss")
    # disjoint in time (placement avoids pos range +/- 0.15 s)
    assert nm.start_s >= pos.end_s or nm.end_s <= pos.start_s
    assert len(res.meta.get("per_occurrence", [])) == 2


def test_metadata_records_pipeline_params(bg_2s):
    backend = SyntheticTTSBackend(sample_rate=16000)
    pipe = _pipeline(seed=3)
    res = pipe.insert(bg_2s, "mi", backend, position_s=0.2)
    meta = res.meta
    assert 5.0 <= meta["snr_db_target"] <= 25.0
    assert 0.9 <= meta["speed_factor"] <= 1.1
    assert isinstance(meta["rir"], bool)
    assert meta["voice_id"] == backend.voice_id


def test_padding_when_word_longer_than_background():
    backend = SyntheticTTSBackend(sample_rate=16000)
    pipe = _pipeline(seed=4)
    short_bg = make_synthetic_background(0.05, sample_rate=16000, seed=0)
    res = pipe.insert(short_bg, "katoromi", backend, position_s=0.0)
    assert len(res.audio) > len(short_bg)  # zero-padded to fit
    occ = res.occurrences[0]
    assert occ.end_s > occ.start_s >= 0


def test_frontend_frames_align_with_occurrence(bg_2s):
    """Occurrence seconds map to frontend frames consistent with the hop."""
    frontend = LogMelFrontend(sample_rate=16000, n_fft=160, hop=80, n_mels=16)
    backend = SyntheticTTSBackend(sample_rate=16000)
    pipe = _pipeline(seed=5)
    res = pipe.insert(bg_2s, "kato", backend, position_s=0.5)
    occ = res.occurrences[0]
    start_frame = int(occ.start_s * 16000 / 80)
    end_frame = int(occ.end_s * 16000 / 80)
    mel = frontend(torch.from_numpy(res.audio).unsqueeze(0))
    n_frames = mel.shape[2]
    assert 0 <= start_frame < end_frame <= n_frames + 5


def test_synthetic_hotwords_unique_and_deterministic():
    w1 = make_synthetic_hotwords(6, rng=np.random.default_rng(7))
    w2 = make_synthetic_hotwords(6, rng=np.random.default_rng(7))
    assert w1 == w2
    assert len(set(w1)) == 6