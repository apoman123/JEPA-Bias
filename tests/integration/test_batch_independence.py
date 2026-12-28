"""F-1 regression: score() must be batch-composition independent.

An item scored alone must give (numerically) the same ``s`` / residuals /
disc-head output as the same item scored in a batch with a batchmate whose
window length differs. The pre-fix batch-min truncation made the score
depend on the shortest window in the batch.
"""

from __future__ import annotations

import numpy as np
import torch

from jepa_bias.audio.frontend import LogMelFrontend
from jepa_bias.models.text_tower import build_vocab, char_tokens, encode_sequences, stub_g2p
from jepa_bias.training.train_verifier import VerifierConfig, VerifierModel

N_CTRL = 2


def _make_batch(specs: list[tuple[int, int]], indices: list[int]) -> dict:
    """Build a scoring batch; ``specs`` = [(candidate_len, start), ...].

    ``indices`` selects which pool items the batch draws (waveform + word),
    so the same item has identical inputs in a solo batch and in a mixed
    batch.
    """
    sr = 16000
    frontend = LogMelFrontend(sample_rate=sr)
    rng = np.random.default_rng(0)
    # Fixed 2-item pool so an item's audio/word never depends on batch size.
    pool = [rng.normal(0.0, 0.02, 5 * sr).astype(np.float32) for _ in range(2)]
    wavs = [pool[i] for i in indices]
    mel = frontend(torch.from_numpy(np.stack(wavs)))
    all_pos = ["katoromi", "cloudbase"]
    all_nm = ["cloudname", "katoromi2"]
    words_pos = [all_pos[i] for i in indices]
    words_nm = [all_nm[i] for i in indices]
    # Fixed vocab (all four words) so id assignment is batch-size independent.
    vocab_p, vocab_c = build_vocab(["katoromi", "cloudbase", "cloudname", "katoromi2"])
    candidate_spans, control_spans = [], []
    for (win, s) in specs:
        candidate_spans.append([(s, s + win)])
        # Control spans depend only on the spec, never on batch position.
        control_spans.append([(300 + 60 * j, 300 + 60 * j + win) for j in range(N_CTRL)])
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
        disc_head=True,
    )
    torch.manual_seed(0)
    model = VerifierModel(config)
    model.eval()
    return model


def _score(model: VerifierModel, batch: dict) -> dict:
    with torch.no_grad():
        return model.score(
            batch["mel"], batch["candidate_spans"], batch["control_spans"],
            batch["phoneme_ids"], batch["char_ids"],
            batch["nm_phoneme_ids"], batch["nm_char_ids"],
        )


def test_score_independent_of_batchmates_window_length():
    model = _model()
    # Short window (20) vs long window (45): the old batch-min truncation
    # would score the long item at 20 frames and the short item identically
    # in a mixed batch vs alone.
    solo_short = _score(model, _make_batch([(20, 50)], [0]))
    solo_long = _score(model, _make_batch([(45, 80)], [1]))
    mixed = _score(model, _make_batch([(20, 50), (45, 80)], [0, 1]))

    for key in ("s", "r_a_raw", "r_nm_raw", "s_contrast", "disc_logit", "disc_prob"):
        # ``s`` z-normalizes by the control spread, amplifying ~1e-7
        # residual float noise to ~1e-5; the old batch-min truncation
        # shifted scores by O(0.1), so this still discriminates the bug.
        tol = (5e-5, 1e-4) if key == "s" else (1e-6, 1e-5)
        assert torch.allclose(mixed[key][0], solo_short[key][0], atol=tol[0], rtol=tol[1]), key
        assert torch.allclose(mixed[key][1], solo_long[key][0], atol=tol[0], rtol=tol[1]), key
    assert torch.allclose(mixed["r_controls"][0], solo_short["r_controls"][0], atol=1e-6, rtol=1e-5)
    assert torch.allclose(mixed["r_controls"][1], solo_long["r_controls"][0], atol=1e-6, rtol=1e-5)
    # window_mask records each item's true length, not the batch max/min
    assert int(mixed["window_mask"][0].sum()) == 20
    assert int(mixed["window_mask"][1].sum()) == 45
    assert mixed["pred_pos"].shape[1] == 45  # padded to batch max, masked
