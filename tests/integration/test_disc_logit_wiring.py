"""Wave-2 F-5 regression: harness sliding-window scoring exposes the
pre-saturation disc_logit max-pool (``disc_logit_max``), which is the
monotone pre-image of ``disc_max`` and stays atomless when probabilities
saturate at float32 1.0.
"""

from __future__ import annotations

import numpy as np
import torch

from jepa_bias.audio.frontend import LogMelFrontend
from jepa_bias.models.text_tower import build_vocab, stub_g2p
from jepa_bias.training.train_verifier import VerifierConfig, VerifierModel

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import scoring  # noqa: E402


def _model() -> VerifierModel:
    config = VerifierConfig(
        d_model=32, n_layers=1, pred_n_layers=1, n_heads=2,
        n_clusters=4, patch_frames=3, max_win=64, control_windows=2,
        disc_head=True,
    )
    torch.manual_seed(0)
    model = VerifierModel(config)
    model.eval()
    return model


def test_disc_logit_max_is_preimage_of_disc_max():
    rng = np.random.default_rng(0)
    wav = rng.normal(0.0, 0.02, 5 * 16000).astype(np.float32)
    frontend = LogMelFrontend(sample_rate=16000)
    mel = frontend(torch.from_numpy(wav).unsqueeze(0)).squeeze(0)
    vocab_p, vocab_c = build_vocab(["katoromi", "cloudbase", "cloudname"])
    with torch.no_grad():
        res = scoring.score_utterance_sliding(
            _model(), mel, ["katoromi"], {"katoromi": "cloudname"},
            stub_g2p, vocab_p, vocab_c, frontend,
            control_windows=2, batch_size=8, seed=0,
        )
    assert res["disc_max"] is not None and res["disc_logit_max"] is not None
    # max-pooling commutes with the monotone sigmoid: sigmoid(max logit)
    # == max prob (up to float32 rounding of the stored probabilities).
    expected = 1.0 / (1.0 + np.exp(-np.asarray(res["disc_logit_max"], dtype=np.float64)))
    assert np.allclose(np.asarray(res["disc_max"], dtype=np.float64), expected, atol=1e-6)
