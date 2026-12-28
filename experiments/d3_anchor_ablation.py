"""WS-D D3.3 anchor-capacity ablation (A15 axis) + anchor analysis.

Trains S-level verifier variants (p1_improved recipe: 4000 steps, seed
20261221, disc-head + include-negatives + lam_disc 1.0) varying ONLY the
GMM anchor capacity:

    k16   gmm.n_clusters=16
    k64   (baseline = existing verifier_p1_improved; re-run here only
           with --also-k64 for a same-session control)
    k128  gmm.n_clusters=128
    none  NO anchor at all (GMM not fitted, posteriors absent -> the
          anchor KL loss is skipped entirely; A15's "none" level
          implemented as anchor-off because DiagonalGMM cannot fit
          K=0 -- documented deviation)

Replication harness (Wave 1, run in Wave 2): >=3 seeds per variant
including a same-session k64 control, with per-seed gate metrics and a
replication_summary.json (mean/std/range). A single --variant run still
works and now uses seeds args.seed..args.seed+seeds-1.

For each run: gmm utilization entropy (same estimator as the training
log), a quick gate-score evaluation (disc/s AUCs), checkpoint + history
saved under outputs/experiments/d3_anchor_<variant>_s<seed>/.

GPU: short S-size bursts only (~5 min/run). Check nvidia-smi first and
keep runs sequential.

Usage (server, GPU1):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/d3_anchor_ablation.py
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/d3_anchor_ablation.py \
        --variant k16 --seeds 3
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
from common import DATA_DIR, OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from jepa_bias.eval.verifier_eval import roc_auc, score_separation
from jepa_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    train_verifier,
)
from train_verifier_exp import (
    EXP_CONFIG,
    build_exp_vocab,
    fit_gmm,
    make_gmm_posterior_fn,
)

VARIANTS = ("k16", "k64", "k128", "none")
# Default replication seeds: >=3 per variant, k64 included as a
# same-session control (the production k64 checkpoint is from a
# different session and is NOT a control).
DEFAULT_SEEDS = (20261221, 20261222, 20261223)


def aggregate_seed_metrics(runs: list[dict]) -> dict:
    """Aggregate per-seed gate metrics: mean / std / range / n.

    Args:
        runs: list of dicts with ``seed`` and ``gate_metrics``.

    Returns:
        Per-metric summary keyed by metric name; ``range`` is
        [min, max] across seeds (not an uncertainty interval).
    """
    import statistics
    out: dict = {"n_seeds": len(runs), "seeds": [r["seed"] for r in runs]}
    keys = sorted({k for r in runs for k in r.get("gate_metrics", {})})
    for k in keys:
        vals = [r["gate_metrics"][k] for r in runs if k in r.get("gate_metrics", {})]
        if vals:
            out[k] = {"mean": round(float(statistics.mean(vals)), 4),
                      "std": round(float(statistics.pstdev(vals)), 4) if len(vals) > 1 else 0.0,
                      "range": [min(vals), max(vals)], "n": len(vals)}
    return out


def run_variant(variant: str, seed: int, steps: int = 4000,
                batch_size: int = 8, output_dir: Path | None = None) -> dict:
    """Train one anchor variant at one seed; write checkpoint + metrics.

    Args:
        variant: k16 / k64 / k128 / none.
        seed: training seed.
        steps, batch_size: training budget.
        output_dir: destination (default d3_anchor_<variant>_s<seed>).

    Returns:
        The written d3_anchor_metrics.json payload.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    out_dir = Path(output_dir) if output_dir else OUT_DIR / f"d3_anchor_{variant}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device, gpu_name = common.get_device()
    log(f"device: {gpu_name} variant={variant} seed={seed}")

    cfg = dict(EXP_CONFIG)
    cfg["seed"] = seed
    cfg["training"]["steps"] = steps
    # p1_improved recipe
    cfg["training"]["disc_head"] = True
    cfg["training"]["include_negatives"] = True
    cfg["training"]["lam_disc"] = 1.0
    n_clusters = {"k16": 16, "k64": 64, "k128": 128, "none": 64}[variant]
    cfg["gmm"]["n_clusters"] = n_clusters
    use_anchor = variant != "none"
    common.set_seed(int(cfg["seed"]))

    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
    frontend = scoring.make_frontend()
    train_waves, train_items = scoring.load_set("train")
    gate_waves, gate_items = scoring.load_set("gate")

    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = VerifierModel(vcfg)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model params: {n_params/1e6:.2f}M")

    batches = scoring.build_training_batches(
        train_waves, train_items, frontend, phoneme_vocab, char_vocab, g2p,
        control_windows=vcfg.control_windows, batch_size=batch_size,
        nm_fallback=vocab["distractors"], seed=int(cfg["seed"]),
        include_negatives=True,
    )
    log(f"training batches: {len(batches)}")

    gmm_entropy = None
    gmm_fn = None
    if use_anchor:
        gmm = fit_gmm(batches, n_clusters, int(cfg["seed"]))
        frames = np.concatenate(
            [b["mel"].numpy().transpose(0, 2, 1).reshape(-1, b["mel"].shape[1])
             for b in batches])[:4000]
        gmm_entropy = gmm.cluster_utilization_entropy(frames)
        log(f"gmm fitted; utilization entropy={gmm_entropy:.4f} (log K={np.log(n_clusters):.4f})")
        gmm_fn = make_gmm_posterior_fn(gmm)
        for b in batches:
            b["gmm_posteriors"] = gmm_fn(b["mel"])

    with common.Timer() as t:
        hist = train_verifier(
            model, batches, vcfg, device=device,
            gmm_posteriors_fn=gmm_fn,
            checkpoint_path=out_dir / "checkpoint.pt",
        )
    log(f"training done in {t.elapsed/60:.1f} min")

    common.write_json(out_dir / "history.json", {
        "history": hist["history"], "val_history": [],
        "config": cfg, "n_params": n_params,
        "train_seconds": round(t.elapsed, 1), "gpu": gpu_name,
        "variant": variant, "anchor": use_anchor,
        "gmm_entropy": round(float(gmm_entropy), 4) if gmm_entropy is not None else None,
    })

    # ---- quick gate evaluation (same protocol as gate2: seed 11) ---------
    model.eval()
    v = scoring.score_gate_set(
        model, gate_waves, gate_items, frontend, phoneme_vocab, char_vocab,
        g2p, control_windows=vcfg.control_windows, batch_size=16, seed=11,
    )
    labels = v["labels"]
    class_arr = np.asarray(v["class_ids"])
    nm_mask = np.isin(class_arr, ["present", "nearmiss"])
    nm_labels = (class_arr[nm_mask] == "present").astype(int)
    pos = v["s"][labels == 1]
    neg = v["s"][labels == 0]
    metrics = {
        "s_auc_present_vs_rest": round(float(roc_auc(v["s"], labels)), 4),
        "s_present_vs_nearmiss": round(float(roc_auc(v["s"][nm_mask], nm_labels)), 4),
        "s_separation": round(float(score_separation(pos, neg)), 4),
    }
    if v.get("disc_logit") is not None:
        metrics["disc_auc_present_vs_rest"] = round(float(roc_auc(v["disc_logit"], labels)), 4)
        metrics["disc_present_vs_nearmiss"] = round(float(roc_auc(v["disc_logit"][nm_mask], nm_labels)), 4)
    log(f"quick gate metrics: {metrics}")

    common.write_json(out_dir / "d3_anchor_metrics.json", {
        "variant": variant, "n_clusters": n_clusters, "anchor": use_anchor,
        "steps": steps, "seed": seed,
        "gmm_utilization_entropy": round(float(gmm_entropy), 4) if gmm_entropy is not None else None,
        "log_K": round(float(np.log(n_clusters)), 4),
        "train_seconds": round(t.elapsed, 1), "n_params_M": round(n_params / 1e6, 2),
        "gate_metrics": metrics,
    })
    log(f"results -> {out_dir}")
    return {"variant": variant, "seed": seed, "output_dir": str(out_dir),
            "gate_metrics": metrics}


def main() -> int:
    """Replication harness: >=3 seeds per variant, incl. same-session k64."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default=None, choices=VARIANTS,
                        help="single variant (default: all four)")
    parser.add_argument("--variants", default=None,
                        help="comma-separated variants (default: k16,k64,k128,none)")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEEDS[0],
                        help="first seed (default: first of DEFAULT_SEEDS)")
    parser.add_argument("--seeds", type=int, default=3,
                        help="number of seeds per variant (>=3 recommended)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    variants = [args.variant] if args.variant else (
        [v.strip() for v in args.variants.split(",")] if args.variants else list(VARIANTS))
    seeds = list(range(args.seed, args.seed + max(1, args.seeds)))
    base = Path(args.output_dir) if args.output_dir else OUT_DIR
    for variant in variants:
        runs = []
        for seed in seeds:
            out = run_variant(variant, seed, steps=args.steps,
                              batch_size=args.batch_size,
                              output_dir=base / f"d3_anchor_{variant}_s{seed}")
            runs.append(out)
        summary = {"variant": variant, "seeds": seeds, "runs": runs,
                   "aggregate": aggregate_seed_metrics(runs)}
        agg_dir = base / f"d3_anchor_{variant}"
        agg_dir.mkdir(parents=True, exist_ok=True)
        common.write_json(agg_dir / "replication_summary.json", summary)
        log(f"replication summary -> {agg_dir / 'replication_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
