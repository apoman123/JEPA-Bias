"""Integration tests: Phase-1 Mode B improvements end-to-end.

Covers negatives inclusion in build_training_batches (P1a), the
discriminative presence head (1b), phoneme-aligned residual scoring (1a),
and the CED-contrastive score output (1c) on top of the tiny CPU config
used by test_training_step.py.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

import scoring  # noqa: E402  (experiments helper; needs sys.path above)

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.data.hotwords import build_near_miss_pairs
from prever_bias.data.insertion import (
    InsertionPipeline,
    SyntheticTTSBackend,
    build_training_batch,
    make_synthetic_hotwords,
)
from prever_bias.data.synthetic import make_synthetic_background
from prever_bias.models.text_tower import build_vocab, stub_g2p
from prever_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    build_param_groups,
    load_checkpoint,
    save_checkpoint,
    set_global_seed,
    train_verifier,
)

SR = 16000
HOP = 80
WORDS = make_synthetic_hotwords(4, rng=np.random.default_rng(7))
NM_MAP = dict(build_near_miss_pairs(WORDS, n_variants=1, seed=0))
PHONEME_VOCAB, CHAR_VOCAB = build_vocab(list(WORDS) + list(NM_MAP.values()))


def _tiny_config(**overrides):
    base = dict(
        n_mels=16, d_model=32, n_layers=1, n_heads=4, ffn_mult=2, patch_frames=3,
        n_clusters=8, max_win=128, phoneme_dim=8, char_dim=4, d_out=16,
        n_phonemes=len(PHONEME_VOCAB), n_chars=len(CHAR_VOCAB),
        steps=3, lr_predictor=1e-3, lr_encoder=1e-4, lr_tower=1e-3,
        control_windows=2, grad_clip=1.0, warmup_frac=0.0, bf16=False, seed=0,
    )
    base.update(overrides)
    return VerifierConfig(**base)


def _frontend():
    return LogMelFrontend(sample_rate=SR, n_fft=160, hop=HOP, n_mels=16)


def _make_batches(seed=0, n=2):
    backend = SyntheticTTSBackend(sample_rate=SR)
    pipe = InsertionPipeline(sample_rate=SR, rng=np.random.default_rng(seed))
    results, words_pos, words_nm = [], [], []
    for i in range(n):
        bg = make_synthetic_background(2.0, sample_rate=SR, seed=seed + i)
        w = WORDS[i % len(WORDS)]
        res = pipe.insert_utterance(bg, w, NM_MAP.get(w), backend)
        results.append(res)
        words_pos.append(w)
        words_nm.append(NM_MAP.get(w, w))
    return [
        build_training_batch(
            results=results,
            frontend=_frontend(),
            words_pos=words_pos,
            words_nm=words_nm,
            phoneme_vocab=PHONEME_VOCAB,
            char_vocab=CHAR_VOCAB,
            control_windows=2,
            hop=HOP,
            sample_rate=SR,
            rng=np.random.default_rng(seed + 100),
        )
    ]


def _score(model, batch):
    model.eval()
    with torch.no_grad():
        out = model(
            batch["mel"], batch["candidate_spans"], batch["control_spans"],
            batch["phoneme_ids"], batch["char_ids"],
            batch["nm_phoneme_ids"], batch["nm_char_ids"],
        )
    return out


# ---------------------------------------------------------------------------
# P1a: negatives inclusion in build_training_batches
# ---------------------------------------------------------------------------

# experiment-convention frontend/hop (scoring module constants: HOP=160)
EXP_SR = 16000
EXP_HOP = 160


def _exp_frontend():
    return LogMelFrontend(sample_rate=EXP_SR, n_fft=400, hop=EXP_HOP, n_mels=16)


def _mixed_items():
    """2 inserted (present) + 2 non-inserted (absent-type negative) items."""
    w1, w2 = WORDS[0], WORDS[1]
    nm1 = NM_MAP.get(w1, w2)
    return (
        [make_synthetic_background(4.0, sample_rate=EXP_SR, seed=i) for i in range(4)],
        [
            {"inserted": True, "word": w1, "nm_word": nm1,
             "pos_span_s": [0.5, 1.0], "nm_span_s": 2.0},
            {"inserted": True, "word": w2, "nm_word": None,
             "pos_span_s": [1.5, 2.0], "nm_span_s": None},
            {"inserted": False, "word": WORDS[2], "nm_word": None,
             "pos_span_s": None, "nm_span_s": None},
            {"inserted": False, "word": WORDS[3], "nm_word": None,
             "pos_span_s": None, "nm_span_s": None},
        ],
    )


def _exp_vocab():
    return build_vocab(sorted(set(WORDS) | set(NM_MAP.values())), g2p_fn=stub_g2p)


def test_build_training_batches_includes_negatives_with_labels():
    waves, items = _mixed_items()
    pv, cv = _exp_vocab()
    batches = scoring.build_training_batches(
        waves, items, _exp_frontend(), pv, cv, stub_g2p,
        control_windows=4, batch_size=2, nm_fallback=list(WORDS), seed=7,
        include_negatives=True,
    )
    total = sum(b["mel"].shape[0] for b in batches)
    assert total == 4  # 2 present + 2 negatives
    labels = torch.cat([b["presence_label"] for b in batches])
    assert labels.shape == (4,)
    assert float(labels.sum()) == 2.0  # exactly the 2 present items are 1
    assert set(labels.tolist()) == {0.0, 1.0}
    for b in batches:
        n_frames = b["mel"].shape[2]
        for cand, _lab in zip(b["candidate_spans"], b["presence_label"].tolist()):
            s, e = cand[0]
            assert 0 <= s < e <= n_frames  # constructed negative windows fit


def test_build_training_batches_default_excludes_negatives():
    waves, items = _mixed_items()
    pv, cv = _exp_vocab()
    batches = scoring.build_training_batches(
        waves, items, _exp_frontend(), pv, cv, stub_g2p,
        control_windows=4, batch_size=2, nm_fallback=list(WORDS), seed=7,
    )
    total = sum(b["mel"].shape[0] for b in batches)
    assert total == 2  # present-only, historical behaviour
    assert all("presence_label" not in b for b in batches)


def test_build_training_batches_negatives_deterministic():
    waves, items = _mixed_items()
    pv, cv = _exp_vocab()
    kwargs = dict(control_windows=4, batch_size=2, nm_fallback=list(WORDS), seed=11)
    b1 = scoring.build_training_batches(waves, items, _exp_frontend(), pv, cv,
                                        stub_g2p, include_negatives=True, **kwargs)
    b2 = scoring.build_training_batches(waves, items, _exp_frontend(), pv, cv,
                                        stub_g2p, include_negatives=True, **kwargs)
    assert len(b1) == len(b2)
    for x, y in zip(b1, b2):
        assert torch.equal(x["presence_label"], y["presence_label"])
        assert x["candidate_spans"] == y["candidate_spans"]
        assert torch.equal(x["mel"], y["mel"])


# ---------------------------------------------------------------------------
# 1b: discriminative presence head
# ---------------------------------------------------------------------------


def test_disc_head_forward_shapes_and_default_absent():
    set_global_seed(0)
    batch = _make_batches(seed=0)[0]
    batch["presence_label"] = torch.tensor([1.0, 0.0])

    model_off = VerifierModel(_tiny_config())
    model_on = VerifierModel(_tiny_config(disc_head=True, lam_disc=0.5))
    # share the trunk weights so the comparison isolates the head's effect
    model_on.load_state_dict(model_off.state_dict(), strict=False)
    out_off = _score(model_off, batch)
    out_on = _score(model_on, batch)
    assert model_off.disc_head is None
    assert "disc_logit" not in out_off

    assert model_on.disc_head is not None
    assert out_on["disc_logit"].shape == (2,)
    assert out_on["disc_prob"].shape == (2,)
    assert torch.isfinite(out_on["disc_logit"]).all()
    assert bool(((out_on["disc_prob"] > 0) & (out_on["disc_prob"] < 1)).all())
    # baseline score s must be unaffected by adding the head
    assert torch.allclose(out_off["s"], out_on["s"], atol=1e-5)


def test_disc_head_trains_bce_and_moves_params():
    set_global_seed(1)
    config = _tiny_config(disc_head=True, lam_disc=0.5)
    model = VerifierModel(config)
    batches = _make_batches(seed=2)
    batches[0]["presence_label"] = torch.tensor([1.0, 0.0])
    before = model.disc_head[0].weight.detach().clone()
    hist = train_verifier(model, batches, config, device="cpu")
    assert "l_disc" in hist["history"]
    assert all(np.isfinite(v) for v in hist["history"]["l_disc"])
    assert not torch.allclose(before, model.disc_head[0].weight.detach())


def test_disc_head_in_param_groups():
    set_global_seed(2)
    config = _tiny_config(disc_head=True)
    model = VerifierModel(config)
    groups = build_param_groups(model, config)
    grouped = {id(p) for g in groups for p in g["params"]}
    # masked_predictor is pretraining-only and intentionally not optimized
    trainable = {
        id(p) for n, p in model.named_parameters()
        if not n.startswith("masked_predictor")
    }
    assert grouped == trainable
    assert any(g["params"] and g["params"][0] is model.disc_head[0].weight
               for g in groups)


def test_disc_head_checkpoint_roundtrip(tmp_path):
    set_global_seed(3)
    config = _tiny_config(disc_head=True, lam_disc=0.5)
    model = VerifierModel(config)
    batch = _make_batches(seed=4)[0]
    batch["presence_label"] = torch.tensor([1.0, 0.0])
    out_orig = _score(model, batch)
    ckpt = tmp_path / "verifier_disc.pt"
    save_checkpoint(model, None, config, ckpt)
    model2 = load_checkpoint(ckpt, config, device="cpu")
    out_loaded = _score(model2, batch)
    assert torch.allclose(out_orig["disc_logit"], out_loaded["disc_logit"], atol=1e-6)
    assert torch.allclose(out_orig["s"], out_loaded["s"], atol=1e-6)


# ---------------------------------------------------------------------------
# 1a: phoneme-aligned residual scoring + 1c: CED-contrastive score
# ---------------------------------------------------------------------------


def test_residual_mode_phoneme_max_changes_scores():
    set_global_seed(5)
    batch = _make_batches(seed=6)[0]
    model_mean = VerifierModel(_tiny_config(residual_mode="mean"))
    model_ph = VerifierModel(_tiny_config(residual_mode="phoneme_max"))
    # identical weights: only the pooling differs
    model_ph.load_state_dict(model_mean.state_dict(), strict=True)
    out_mean = _score(model_mean, batch)
    out_ph = _score(model_ph, batch)
    assert out_mean["r_a_raw"].shape == out_ph["r_a_raw"].shape == (2,)
    assert torch.isfinite(out_ph["r_a_raw"]).all()
    assert torch.isfinite(out_ph["r_nm_raw"]).all()
    assert torch.isfinite(out_ph["s"]).all()
    # max-pooling of segment residuals != whole-window mean (not all equal)
    assert not torch.allclose(out_mean["r_a_raw"], out_ph["r_a_raw"], atol=1e-4)


def test_s_contrast_output_present_and_finite():
    set_global_seed(6)
    config = _tiny_config(lam_c=1.0)
    model = VerifierModel(config)
    batch = _make_batches(seed=7)[0]
    out = _score(model, batch)
    assert out["s_contrast"].shape == (2,)
    assert torch.isfinite(out["s_contrast"]).all()
    # CED term participates in training when lam_c > 0
    hist = train_verifier(model, [batch], _tiny_config(lam_c=1.0, steps=2),
                          device="cpu")
    assert "l_ced" in hist["history"]


def test_default_config_output_keys_baseline_preserved():
    set_global_seed(7)
    model = VerifierModel(_tiny_config())
    batch = _make_batches(seed=8)[0]
    out = _score(model, batch)
    legacy_keys = {
        "r_a_raw", "r_nm_raw", "r_controls", "s", "anchor_logits", "target",
        "pred_pos", "pred_nm", "ced_anchor", "e_h_pos", "neg_embs",
    }
    assert legacy_keys.issubset(out.keys())
    assert "disc_logit" not in out  # head off by default
    # s is deterministic across repeated scoring
    out2 = _score(model, batch)
    assert torch.allclose(out["s"], out2["s"], atol=1e-6)