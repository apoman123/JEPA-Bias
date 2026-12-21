"""Integration tests: VerifierModel.score() internals.

Guards two audit fixes in ``score()``:
1. Predictor call economy -- one forward for the positive conditioning,
   one shared forward for all control windows, one for the near-miss
   (previously the control loop and the returned dict each recomputed
   identical forwards; with dropout > 0 that desynchronised L_pred from
   the residual Mode B scores).
2. Score determinism for identical inputs.
"""

from __future__ import annotations

import numpy as np
import torch

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.models.text_tower import build_vocab, char_tokens, encode_sequences, stub_g2p
from prever_bias.training.train_verifier import VerifierConfig, VerifierModel

B = 2
N_CTRL = 2
WIN = 40


def _tiny_batch() -> dict:
    """Build a minimal scoring batch without the TTS insertion pipeline.

    Returns:
        Batch dict with mel, candidate_spans, control_spans and the
        phoneme/char id tensors for positive and near-miss words.
    """
    sr = 16000
    frontend = LogMelFrontend(sample_rate=sr)
    rng = np.random.default_rng(0)
    wavs = [rng.normal(0.0, 0.02, 5 * sr).astype(np.float32) for _ in range(B)]
    mel = frontend(torch.from_numpy(np.stack(wavs)))
    n_frames = mel.shape[2]
    assert n_frames > 320, "test utterances too short for the fixed spans"

    words_pos = ["katoromi", "cloudbase"]
    words_nm = ["cloudname", "katoromi2"]
    vocab_p, vocab_c = build_vocab(words_pos + words_nm)
    candidate_spans: list[list[tuple[int, int]]] = []
    control_spans: list[list[tuple[int, int]]] = []
    for i in range(B):
        s = 50 + 30 * i
        candidate_spans.append([(s, s + WIN)])
        control_spans.append(
            [(200 + 60 * j + 10 * i, 200 + 60 * j + 10 * i + WIN) for j in range(N_CTRL)]
        )
    return {
        "mel": mel,
        "candidate_spans": candidate_spans,
        "control_spans": control_spans,
        "phoneme_ids": encode_sequences([list(stub_g2p(w)) for w in words_pos], vocab_p),
        "char_ids": encode_sequences([char_tokens(w) for w in words_pos], vocab_c),
        "nm_phoneme_ids": encode_sequences([list(stub_g2p(w)) for w in words_nm], vocab_p),
        "nm_char_ids": encode_sequences([char_tokens(w) for w in words_nm], vocab_c),
    }


def _model() -> VerifierModel:
    config = VerifierConfig(
        d_model=32, n_layers=1, pred_n_layers=1, n_heads=2,
        n_clusters=4, patch_frames=3, max_win=64, control_windows=N_CTRL,
    )
    torch.manual_seed(0)
    return VerifierModel(config)


def _score(model: VerifierModel, batch: dict) -> dict:
    return model.score(
        batch["mel"], batch["candidate_spans"], batch["control_spans"],
        batch["phoneme_ids"], batch["char_ids"],
        batch["nm_phoneme_ids"], batch["nm_char_ids"],
    )


def test_score_predictor_call_economy():
    """score() must run exactly 3 predictor forwards (pos / shared ctrl / nm)."""
    batch = _tiny_batch()
    model = _model()
    calls = {"n": 0}
    orig_forward = model.predictor.forward

    def counting_forward(*args, **kwargs):
        calls["n"] += 1
        return orig_forward(*args, **kwargs)

    model.predictor.forward = counting_forward
    out = _score(model, batch)
    # Old behaviour: 1 (pos) + N_CTRL (ctrl loop) + 1 (dict recompute) + 1
    # (nm) = 5 forwards; the fix makes it 3.
    assert calls["n"] == 3
    assert out["s"].shape == (B,)
    assert out["r_controls"].shape == (B, N_CTRL)
    assert out["pred_pos"].shape == (B, WIN, 32)
    assert bool(torch.isfinite(out["s"]).all())


def test_score_determinism_same_inputs():
    """Identical inputs must give bit-identical scores (dropout = 0)."""
    batch = _tiny_batch()
    model = _model()
    out1 = _score(model, batch)
    out2 = _score(model, batch)
    assert torch.equal(out1["s"], out2["s"])
    assert torch.equal(out1["r_a_raw"], out2["r_a_raw"])
    assert torch.equal(out1["r_controls"], out2["r_controls"])


def test_score_mode_b_sign_convention():
    """s = z(r_nm) - z(r_a): larger s must mean 'more present'.

    Synthetic check on the normalization algebra: when the near-miss
    residual is larger than the positive residual, s must be positive.
    Verified through the public outputs (r_a_raw vs r_nm_raw) against s.
    """
    batch = _tiny_batch()
    model = _model()
    out = _score(model, batch)
    r_a, r_nm = out["r_a_raw"], out["r_nm_raw"]
    s = out["s"]
    # s is the difference of per-item z-scores against the same controls,
    # so sign(s) must agree with sign(r_nm - r_a) whenever the control
    # spread is non-degenerate.
    ctrl_std = out["r_controls"].std(dim=1)
    mask = ctrl_std > 1e-6
    if bool(mask.any()):
        agree = ((r_nm - r_a)[mask] > 0) == (s[mask] > 0)
        assert bool(agree.all()), "Mode B sign convention broken"