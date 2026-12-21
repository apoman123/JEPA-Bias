"""Easy-case diagnostic: does the Mode B mechanism learn a trivial version?

Trains on high-SNR clean insertions (word at 20-25 dB over synthetic
background) and evaluates separation on a held-out easy set every 200
steps. Rising separation => the conditioning/scoring machinery works and
the real-data problem is difficulty/training budget. Flat separation =>
a mechanism bug (e_h conditioning dead, target misalignment, ...).

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/diag_easy.py [--steps 800]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import DATA_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from prever_bias.data.insertion import InsertionPipeline
from prever_bias.data.synthetic import make_synthetic_background
from prever_bias.eval.verifier_eval import roc_auc, score_separation
from prever_bias.models.text_tower import build_vocab
from prever_bias.training.train_verifier import VerifierConfig, VerifierModel, set_global_seed
from tts_backend import make_backend

from run_ablations_real import BASE_CFG, custom_train_step
from train_verifier_exp import fit_gmm, make_gmm_posterior_fn


def build_easy_set(n: int, snr: tuple, seed: int):
    """Build easy insertion items (loud word over synthetic background).

    Args:
        n: Number of items.
        snr: (min, max) insertion SNR dB (high = easy).
        seed: RNG seed.

    Returns:
        Tuple (waveforms, items metas, word list).
    """
    import json

    vocab = json.loads((DATA_DIR / "vocab" / "vocab.json").read_text())
    words = vocab["core"][:40]
    nm_map = vocab["nm_map"]
    backend = make_backend("piper:en_US-lessac-high", DATA_DIR / "piper_cache", DATA_DIR / "piper_models")
    rng = np.random.default_rng(seed)
    pipe = InsertionPipeline(sample_rate=16000, snr_db=snr, speed_perturb_range=(0.95, 1.05),
                             rir_prob=0.0, rng=np.random.default_rng(seed + 1))
    waves, items = [], []
    for i in range(n):
        bg = make_synthetic_background(4.0, 16000, seed=seed + 1000 + i)
        w = words[i % len(words)]
        nm = nm_map.get(w, w)
        res = pipe.insert_utterance(bg, w, nm, backend)
        pos = next(o for o in res.occurrences if o.kind == "pos")
        waves.append(res.audio)
        items.append({"class": "present", "word": w, "nm_word": nm,
                      "span_s": (pos.start_s, pos.end_s), "seg_id": f"easy{i}",
                      "inserted": True, "pos_span_s": (pos.start_s, pos.end_s)})
    return waves, items, words


def main() -> int:
    """Run the easy-case training diagnostic.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()

    device, gpu_name = common.get_device()
    log(f"easy-case diagnostic on {gpu_name}")
    set_global_seed(20261221)

    train_waves, train_items, words = build_easy_set(300, (20.0, 25.0), seed=11)
    # eval: 60 present + 60 absent over the SAME easy backgrounds (no
    # insertion) so separation is measurable
    eval_waves, eval_items = [], []
    pw, pi, _ = build_easy_set(60, (20.0, 25.0), seed=77)
    eval_waves.extend(pw)
    eval_items.extend(pi)
    rng_eval = np.random.default_rng(5)
    for i in range(60):
        bg = make_synthetic_background(4.0, 16000, seed=77 + 1000 + i)
        w = words[i % len(words)]
        nm = train_items[i % len(train_items)]["nm_word"]
        span_s = float(rng_eval.uniform(0.3, 3.2))
        eval_waves.append(bg)
        eval_items.append({"class": "absent", "word": w, "nm_word": nm,
                           "span_s": (span_s, span_s + 0.5), "seg_id": f"easy_abs{i}"})

    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    all_words = sorted(set(words) | {it["nm_word"] for it in train_items})
    phoneme_vocab, char_vocab = build_vocab(all_words, g2p_fn=g2p)
    frontend = scoring.make_frontend()

    batches = scoring.build_training_batches(
        train_waves, train_items, frontend, phoneme_vocab, char_vocab, g2p,
        control_windows=8, batch_size=8, nm_fallback=None, seed=20261221,
    )
    log(f"easy train batches: {len(batches)}")
    gmm = fit_gmm(batches, 64, 20261221)
    gmm_fn = make_gmm_posterior_fn(gmm)

    vcfg = VerifierConfig.from_dict(BASE_CFG)
    vcfg.steps = args.steps
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = VerifierModel(vcfg)
    model.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.predictor.parameters()), "lr": vcfg.lr_predictor},
            {"params": list(model.tower.parameters()), "lr": vcfg.lr_tower},
            {"params": list(model.encoder.parameters()), "lr": vcfg.lr_encoder},
        ]
    )
    warmup = int(vcfg.warmup_frac * vcfg.steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup) if s < warmup
        else 0.5 * (1 + np.cos(np.pi * min(1.0, (s - warmup) / max(1, vcfg.steps - warmup)))),
    )

    model.train()
    for step in range(vcfg.steps):
        batch = batches[step % len(batches)]
        lam_k = 1.0 if step < 0.3 * vcfg.steps else 0.1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            posteriors = gmm_fn(batch["mel"].cpu())
            loss, parts = custom_train_step(model, batch, device, vcfg, lam_k, "soft", "B", posteriors, None)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), vcfg.grad_clip)
        optimizer.step()
        scheduler.step()
        if (step + 1) % 200 == 0:
            model.eval()
            v = scoring.score_gate_set(
                model, eval_waves, eval_items, frontend, phoneme_vocab, char_vocab,
                g2p, control_windows=8, batch_size=16, seed=5,
            )
            model.train()
            s, labels = v["s"], v["labels"]
            pos, neg = s[labels == 1], s[labels == 0]
            sep = float(score_separation(pos, neg)) if len(pos) and len(neg) else 0.0
            log(
                f"step {step+1}: loss={parts['total']:.3f} pred={parts['l_pred']:.3f} "
                f"margin={parts['l_margin']:.3f} | eval auc={roc_auc(s, labels):.3f} "
                f"sep={sep:+.3f} mean_s(pres)={pos.mean():+.3f} mean_s(abs)={neg.mean():+.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())