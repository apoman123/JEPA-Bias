"""Diagnostic training run with component-level logging.

Trains the verifier on a subset of the insertion train set while logging
loss components (l_pred / l_margin / l_anchor) every 100 steps and gate
separation/AUC every 300 steps. Purpose: tell apart "undertrained" from
"signal not learnable" (window misalignment, degenerate scoring, etc.).

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/diag_train.py [--steps 1500]
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from prever_bias.eval.verifier_eval import roc_auc, score_separation
from prever_bias.models.text_tower import build_vocab
from prever_bias.training.train_verifier import VerifierConfig, VerifierModel, set_global_seed

from run_ablations_real import BASE_CFG, custom_train_step
from train_verifier_exp import fit_gmm, make_gmm_posterior_fn


def main() -> int:
    """Run the diagnostic training loop.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()

    device, gpu_name = common.get_device()
    log(f"diag training on {gpu_name}, steps={args.steps}")
    set_global_seed(20261221)

    vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(common.DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    words = sorted(
        set(vocab["core"]) | set(vocab["distractors"])
        | {w for ws in vocab.get("nm_variants", {}).values() for w in ws}
    )
    phoneme_vocab, char_vocab = build_vocab(words, g2p_fn=g2p)
    frontend = scoring.make_frontend()

    train_waves, train_items = scoring.load_set("train")
    gate_waves_all, gate_items_all = scoring.load_set("gate")
    per_class_n = 100
    eval_idx = []
    for cls in ("present", "absent", "nearmiss"):
        idx = [i for i, it in enumerate(gate_items_all) if it["class"] == cls][:per_class_n]
        eval_idx.extend(idx)
    eval_waves = [gate_waves_all[i] for i in eval_idx]
    eval_items = [gate_items_all[i] for i in eval_idx]

    batches = scoring.build_training_batches(
        train_waves, train_items, frontend, phoneme_vocab, char_vocab, g2p,
        control_windows=8, batch_size=8, nm_fallback=vocab["distractors"], seed=20261221,
    )[:151]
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

    def evaluate() -> dict:
        model.eval()
        v = scoring.score_gate_set(
            model, eval_waves, eval_items, frontend, phoneme_vocab, char_vocab,
            g2p, control_windows=vcfg.control_windows, batch_size=16, seed=5,
        )
        model.train()
        pos, neg = v["s"][v["labels"] == 1], v["s"][v["labels"] == 0]
        sep = float(score_separation(pos, neg)) if len(pos) and len(neg) else 0.0
        pres = v["s"][np.asarray([c == "present" for c in v["class_ids"]])]
        nms = v["s"][np.asarray([c == "nearmiss" for c in v["class_ids"]])]
        sep_pn = float(score_separation(pres, nms)) if len(pres) and len(nms) else 0.0
        return {
            "auc": float(roc_auc(v["s"], v["labels"])),
            "sep": sep,
            "sep_present_vs_nm": sep_pn,
            "mean_s_present": float(pres.mean()),
            "mean_s_absent_nm": float(neg.mean()),
        }

    model.train()
    for step in range(vcfg.steps):
        batch = batches[step % len(batches)]
        mel = batch["mel"].to(device)
        lam_k = (
            vcfg.anchor_weight_start
            + (vcfg.anchor_weight_end - vcfg.anchor_weight_start)
            * min(1.0, step / max(1, vcfg.anchor_decay_frac * vcfg.steps))
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            posteriors = gmm_fn(batch["mel"].cpu())
            loss, parts = custom_train_step(
                model, batch, device, vcfg, lam_k, "soft", "B", posteriors, None
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), vcfg.grad_clip)
        optimizer.step()
        scheduler.step()
        if (step + 1) % 100 == 0:
            log(
                f"step {step+1}/{vcfg.steps}: total={parts['total']:.3f} "
                f"pred={parts['l_pred']:.3f} margin={parts['l_margin']:.3f} "
                f"anchor={parts['l_anchor']:.3f} lam_k={lam_k:.2f}"
            )
        if (step + 1) % 300 == 0:
            m = evaluate()
            log(
                f"step {step+1} EVAL: auc={m['auc']:.3f} sep={m['sep']:.3f} "
                f"sep_p_vs_nm={m['sep_present_vs_nm']:.3f} "
                f"mean_s(present)={m['mean_s_present']:.3f} mean_s(neg)={m['mean_s_absent_nm']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())