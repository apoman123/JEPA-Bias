"""System test: in-process end-to-end pipeline on synthetic data (mini Gate 0).

Exercises library composition directly (not the CLI script): corpus ->
insertion -> training -> scoring -> calibration/gate -> fusion decode ->
metrics. The subprocess run of ``scripts/run_smoke.py`` is covered by
test_system_smoke_script.py.
"""

import numpy as np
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
from prever_bias.eval.verifier_eval import ece, roc_auc
from prever_bias.integration.logits_fusion import MockLLMAsr
from prever_bias.models.calibrator import CalibratedGate, GateConfig, PlattCalibrator
from prever_bias.models.text_tower import build_vocab
from prever_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    set_global_seed,
    train_verifier,
)

SR = 16000
HOP = 80


def _score_one(model, audio, span_s, word, nm_word, frontend, pv, cv, rng):
    batch = collate_scoring_batch(
        waveforms=[audio],
        candidate_spans_s=[span_s],
        candidate_words=[word],
        nm_words=[nm_word],
        frontend=frontend,
        phoneme_vocab=pv,
        char_vocab=cv,
        control_windows=2,
        hop=HOP,
        sample_rate=SR,
        rng=rng,
    )
    with torch.no_grad():
        out = model(
            batch["mel"], batch["candidate_spans"], batch["control_spans"],
            batch["phoneme_ids"], batch["char_ids"],
            batch["nm_phoneme_ids"], batch["nm_char_ids"],
        )
    return float(out["s"].item())


def test_end_to_end_mini_pipeline():
    set_global_seed(2026)
    words = make_synthetic_hotwords(4, rng=np.random.default_rng(7))
    nm_map = dict(build_near_miss_pairs(words, n_variants=1, seed=0))
    pv, cv = build_vocab(words + list(nm_map.values()))
    backend = SyntheticTTSBackend(sample_rate=SR)
    pipe = InsertionPipeline(sample_rate=SR, rng=np.random.default_rng(1))
    frontend = LogMelFrontend(sample_rate=SR, n_fft=160, hop=HOP, n_mels=16)

    # -- training data: 2 inserted utterances --------------------------------
    results, pos_words, nm_words = [], [], []
    for i in range(2):
        bg = make_synthetic_background(2.0, SR, seed=100 + i)
        w = words[i % len(words)]
        res = pipe.insert_utterance(bg, w, nm_map.get(w), backend)
        results.append(res)
        pos_words.append(w)
        nm_words.append(nm_map.get(w, w))
    batch = build_training_batch(
        results, frontend, pos_words, nm_words, pv, cv,
        control_windows=2, hop=HOP, sample_rate=SR, rng=np.random.default_rng(2),
    )

    config = VerifierConfig(
        n_mels=16, d_model=32, n_layers=1, n_heads=4, patch_frames=3,
        n_clusters=8, max_win=512, phoneme_dim=8, char_dim=4, d_out=16,
        n_phonemes=len(pv), n_chars=len(cv),
        steps=2, control_windows=2, seed=2026,
    )
    model = VerifierModel(config)
    hist = train_verifier(model, [batch], config, device="cpu")
    assert np.isfinite(hist["history"]["total"]).all()

    # -- held-out scoring: 2 positives + 2 negatives --------------------------
    model.eval()
    rng = np.random.default_rng(3)
    scores, labels = [], []
    for i in range(2):
        bg = make_synthetic_background(2.0, SR, seed=200 + i)
        w = words[(i + 2) % len(words)]
        nm_w = nm_map.get(w, w)

        res_pos = pipe.insert_utterance(bg, w, nm_w, backend)
        pos = next(o for o in res_pos.occurrences if o.kind == "pos")
        scores.append(_score_one(model, res_pos.audio, (pos.start_s, pos.end_s),
                                 w, nm_w, frontend, pv, cv, rng))
        labels.append(1.0)

        res_neg = pipe.insert_utterance(bg, None, None, backend)
        span = (float(rng.uniform(0.3, 1.2)), 0.0)
        scores.append(_score_one(model, res_neg.audio, span, w, nm_w,
                                 frontend, pv, cv, rng))
        labels.append(0.0)

    scores_arr = np.asarray(scores)
    labels_arr = np.asarray(labels)
    assert scores_arr.shape == (4,)

    # -- metrics ---------------------------------------------------------------
    auc = roc_auc(scores_arr, labels_arr)
    assert 0.0 <= auc <= 1.0

    # -- calibration + gate (loose target: 4 samples only) ---------------------
    gate = CalibratedGate(PlattCalibrator(), GateConfig(target_fpr=0.5))
    gate.fit(scores_arr, labels_arr)
    probs = gate.predict_proba(scores_arr)
    assert 0.0 <= gate.threshold <= 1.0
    achieved_fpr = float((probs[labels_arr == 0] >= gate.threshold).mean())
    assert achieved_fpr <= 0.5 + 1e-9
    assert ece(probs, labels_arr) <= 1.0

    # -- fusion decode step -----------------------------------------------------
    mock = MockLLMAsr()
    any_verified = bool((probs >= gate.threshold).any())
    decoded = mock.transcribe(
        verified_words=["cuda"] if any_verified else [], alpha_gate=0.5, max_len=2
    )
    assert isinstance(decoded, list) and len(decoded) >= 1
    assert all(isinstance(t, str) for t in decoded)