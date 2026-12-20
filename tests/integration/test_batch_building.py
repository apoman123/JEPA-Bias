"""Integration tests: batch building and collation."""

import numpy as np
import pytest
import torch

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.data.hotwords import build_near_miss_pairs
from prever_bias.data.insertion import (
    InsertionPipeline,
    SyntheticTTSBackend,
    build_training_batch,
    collate_scoring_batch,
    make_synthetic_hotwords,
)
from prever_bias.data.synthetic import make_synthetic_background
from prever_bias.models.text_tower import build_vocab

SR = 16000
HOP = 80
WORDS = make_synthetic_hotwords(4, rng=np.random.default_rng(7))
NM_PAIRS = build_near_miss_pairs(WORDS, n_variants=1, seed=0)
NM_MAP = dict(NM_PAIRS)
PHONEME_VOCAB, CHAR_VOCAB = build_vocab(list(WORDS) + list(NM_MAP.values()))


def _frontend():
    return LogMelFrontend(sample_rate=SR, n_fft=160, hop=HOP, n_mels=16)


def _results(n=3, seed=0):
    backend = SyntheticTTSBackend(sample_rate=SR)
    pipe = InsertionPipeline(sample_rate=SR, rng=np.random.default_rng(seed))
    out = []
    for i in range(n):
        bg = make_synthetic_background(2.0, sample_rate=SR, seed=seed + i)
        w = WORDS[i % len(WORDS)]
        res = pipe.insert_utterance(bg, w, NM_MAP.get(w), backend)
        out.append((res, w))
    return out


def test_build_training_batch_shapes():
    items = _results(3, seed=10)
    frontend = _frontend()
    batch = build_training_batch(
        results=[r for r, _w in items],
        frontend=frontend,
        words_pos=[w for _r, w in items],
        words_nm=[NM_MAP[w] for _r, w in items],
        phoneme_vocab=PHONEME_VOCAB,
        char_vocab=CHAR_VOCAB,
        control_windows=2,
        hop=HOP,
        sample_rate=SR,
        rng=np.random.default_rng(0),
    )
    mel = batch["mel"]
    assert mel.shape[0] == 3
    assert mel.shape[1] == 16
    assert torch.isfinite(mel).all()
    n_frames = mel.shape[2]
    assert len(batch["candidate_spans"]) == 3
    assert len(batch["control_spans"]) == 3
    for cand, controls in zip(batch["candidate_spans"], batch["control_spans"]):
        s, e = cand[0]
        assert 0 <= s < e <= n_frames
        for cs, ce in controls:
            assert 0 <= cs < ce <= n_frames
            assert ce <= s or cs >= e  # no overlap with candidate
    assert batch["phoneme_ids"].shape[0] == 3
    assert batch["char_ids"].shape[1] > 0


def test_build_training_batch_requires_pos():
    backend = SyntheticTTSBackend(sample_rate=SR)
    pipe = InsertionPipeline(sample_rate=SR, rng=np.random.default_rng(0))
    bg = make_synthetic_background(2.0, sample_rate=SR, seed=0)
    res = pipe.insert_utterance(bg, None, None, backend)  # no occurrences
    with pytest.raises(ValueError):
        build_training_batch(
            results=[res],
            frontend=_frontend(),
            words_pos=["kato"],
            words_nm=["tuseni"],
            phoneme_vocab=PHONEME_VOCAB,
            char_vocab=CHAR_VOCAB,
            hop=HOP,
            sample_rate=SR,
        )


def test_build_training_batch_rejects_mixed_lengths():
    backend = SyntheticTTSBackend(sample_rate=SR)
    pipe = InsertionPipeline(sample_rate=SR, rng=np.random.default_rng(0))
    res1 = pipe.insert(make_synthetic_background(2.0, sample_rate=SR, seed=0),
                       WORDS[0], backend)
    res2 = pipe.insert(make_synthetic_background(1.0, sample_rate=SR, seed=1),
                       WORDS[1], backend)
    with pytest.raises(ValueError):
        build_training_batch(
            results=[res1, res2],
            frontend=_frontend(),
            words_pos=[WORDS[0], WORDS[1]],
            words_nm=[NM_MAP.get(WORDS[0], WORDS[0]), NM_MAP.get(WORDS[1], WORDS[1])],
            phoneme_vocab=PHONEME_VOCAB,
            char_vocab=CHAR_VOCAB,
            hop=HOP,
            sample_rate=SR,
        )


def test_collate_scoring_batch_custom_spans():
    wavs = [make_synthetic_background(2.0, sample_rate=SR, seed=i) for i in range(2)]
    batch = collate_scoring_batch(
        waveforms=wavs,
        candidate_spans_s=[(0.5, 1.0), (1.0, 1.5)],
        candidate_words=[WORDS[0], WORDS[1]],
        nm_words=[NM_MAP.get(WORDS[0], WORDS[0]), NM_MAP.get(WORDS[1], WORDS[1])],
        frontend=_frontend(),
        phoneme_vocab=PHONEME_VOCAB,
        char_vocab=CHAR_VOCAB,
        control_windows=2,
        hop=HOP,
        sample_rate=SR,
        rng=np.random.default_rng(3),
    )
    assert batch["mel"].shape == (2, 16, batch["mel"].shape[2])
    # candidate start frame should track the span start
    s0 = batch["candidate_spans"][0][0][0]
    assert abs(s0 - int(0.5 * SR / HOP)) <= 1
    assert batch["nm_phoneme_ids"].shape[0] == 2


def test_collate_rejects_misaligned_lists():
    wav = make_synthetic_background(1.0, sample_rate=SR, seed=0)
    with pytest.raises(ValueError):
        collate_scoring_batch(
            waveforms=[wav],
            candidate_spans_s=[(0.1, 0.2), (0.3, 0.4)],  # misaligned
            candidate_words=[WORDS[0]],
            nm_words=[WORDS[1]],
            frontend=_frontend(),
            phoneme_vocab=PHONEME_VOCAB,
            char_vocab=CHAR_VOCAB,
            hop=HOP,
            sample_rate=SR,
        )