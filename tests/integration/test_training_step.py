"""Integration tests: verifier training step, determinism, checkpoints, anchor."""

import numpy as np
import torch

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.data.gmm import DiagonalGMM
from prever_bias.data.hotwords import build_near_miss_pairs
from prever_bias.data.insertion import (
    InsertionPipeline,
    SyntheticTTSBackend,
    build_training_batch,
    make_synthetic_hotwords,
)
from prever_bias.data.synthetic import make_synthetic_background
from prever_bias.models.text_tower import build_vocab
from prever_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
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


def test_training_runs_and_losses_finite():
    set_global_seed(0)
    config = _tiny_config()
    model = VerifierModel(config)
    batches = _make_batches(seed=0)
    before = model.predictor.out_proj.weight.detach().clone()
    hist = train_verifier(model, batches, config, device="cpu")
    assert len(hist["history"]["total"]) == config.steps
    assert all(np.isfinite(v) for v in hist["history"]["total"])
    after = model.predictor.out_proj.weight.detach()
    assert not torch.allclose(before, after)  # parameters moved


def test_training_determinism_same_seed():
    def run():
        set_global_seed(123)
        config = _tiny_config()
        model = VerifierModel(config)
        batches = _make_batches(seed=5)
        return train_verifier(model, batches, config, device="cpu")["history"]["total"]

    h1, h2 = run(), run()
    assert len(h1) == len(h2)
    assert all(abs(a - b) < 1e-6 for a, b in zip(h1, h2))


def test_checkpoint_roundtrip_identical_scores(tmp_path):
    set_global_seed(7)
    config = _tiny_config()
    model = VerifierModel(config)
    batches = _make_batches(seed=9)
    train_verifier(model, batches, config, device="cpu")
    ckpt = tmp_path / "verifier.pt"
    save_checkpoint(model, None, config, ckpt)
    assert ckpt.exists()

    out_orig = _score(model, batches[0])
    model2 = load_checkpoint(ckpt, config, device="cpu")
    out_loaded = _score(model2, batches[0])
    assert torch.allclose(out_orig["s"], out_loaded["s"], atol=1e-6)
    assert torch.allclose(out_orig["r_a_raw"], out_loaded["r_a_raw"], atol=1e-6)


def test_gmm_anchor_loss_participates():
    set_global_seed(11)
    config = _tiny_config()
    model = VerifierModel(config)
    batches = _make_batches(seed=3)

    # fit the anchor GMM on the batch mel frames
    frames = np.concatenate(
        [b["mel"].numpy().transpose(0, 2, 1).reshape(-1, b["mel"].shape[1]) for b in batches]
    )
    gmm = DiagonalGMM(n_components=8, seed=0).fit(frames)

    def posterior_fn(mel):
        b, m, t = mel.shape
        f = mel.detach().numpy().transpose(0, 2, 1).reshape(-1, m)
        post = gmm.soft_posteriors(f).reshape(b, t, -1)
        return torch.from_numpy(post.astype(np.float32))

    hist = train_verifier(
        model, batches, config, device="cpu", gmm_posteriors_fn=posterior_fn
    )
    assert "l_anchor" in hist["history"]
    assert hist["history"]["l_anchor"], "anchor loss should be recorded"
    assert all(np.isfinite(v) for v in hist["history"]["l_anchor"])


def test_score_shapes_and_finiteness():
    set_global_seed(13)
    config = _tiny_config()
    model = VerifierModel(config)
    batches = _make_batches(seed=4)
    out = _score(model, batches[0])
    b = batches[0]["mel"].shape[0]
    assert out["s"].shape == (b,)
    assert out["r_a_raw"].shape == (b,)
    assert out["r_controls"].shape == (b, 2)
    assert out["anchor_logits"].shape[:2] == (b, batches[0]["mel"].shape[2])
    for key in ("s", "r_a_raw", "r_nm_raw"):
        assert torch.isfinite(out[key]).all()
    # normalized score should be roughly centered (controls z-score it)
    assert float(out["s"].abs().mean()) < 10.0