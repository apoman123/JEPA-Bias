"""WS-D D3.3 anchor analysis: GMM/anchor-head entropy + utilization summary.

Two sources:
1. cached d3_extract npz -> per-item anchor-head posterior entropy (mean over
   frames) + argmax histogram over the gate set -> encoder-side anchor
   utilization for each trained checkpoint;
2. d3_anchor_<variant>/d3_anchor_metrics.json -> GMM-fit utilization
   entropy (mel side, training-time estimator) + quick gate metrics for the
   A15 retrain ladder (k16/k64/k128/none).

Writes docs-ready JSON: outputs/experiments/d3_representation/d3_anchor_analysis.json

Usage (CPU):
    .venv-gpu/bin/python experiments/d3_anchor_analysis.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import OUT_DIR, log

D3_DIR = OUT_DIR / "d3_representation"

# checkpoint name -> (extract name, kind)
CKPTS = {
    "en_p1": ("d3_extract_en_p1.npz", "EN production verifier_p1_improved (k64)"),
    "zh_p1": ("d3_extract_zh_p1.npz", "ZH production verifier_zh_p1 (k64)"),
    "en_116h": ("d3_extract_en_116h.npz", "EN verifier_116h (k64, 8k steps)"),
    "anchor_k16": ("d3_extract_anchor_k16.npz", "A15 retrain k16"),
    "anchor_k128": ("d3_extract_anchor_k128.npz", "A15 retrain k128"),
    "anchor_none": ("d3_extract_anchor_none.npz", "A15 retrain anchor-off"),
    "scale_s_zh_random": ("d3_extract_scale_s_zh_random.npz", "Agent A S/random ZH seed 20261221"),
    "scale_s22_zh_random": ("d3_extract_scale_s22_zh_random.npz", "Agent A S/random ZH seed 20261222"),
    "scale_s23_zh_random": ("d3_extract_scale_s23_zh_random.npz", "Agent A S/random ZH seed 20261223"),
    "scale_m_zh_random_m21": ("d3_extract_scale_m_zh_random_m21.npz", "Agent A M/random ZH seed 20261221"),
}


def anchor_stats(npz_path: Path) -> dict:
    """Anchor-head entropy + utilization from a cached extraction."""
    z = np.load(npz_path)
    ent = z["anchor_entropy_mean"]  # (N,)
    hist = z["anchor_argmax_hist"]  # (N, K) summed hard assignments
    K = hist.shape[1]
    total = hist.sum(axis=0)
    p = total / total.sum()
    nz = p[p > 0]
    util_entropy = float(-(nz * np.log(nz)).sum())
    frac_used = float((p > 0).mean())
    # effective clusters (perplexity of the utilization distribution)
    eff = float(np.exp(util_entropy))
    return {
        "K": int(K),
        "anchor_posterior_entropy_mean": round(float(ent.mean()), 4),
        "anchor_posterior_entropy_std": round(float(ent.std()), 4),
        "log_K": round(float(np.log(K)), 4),
        "normalized_entropy": round(float(ent.mean() / np.log(K)), 4),
        "utilization_entropy_nats": round(util_entropy, 4),
        "normalized_utilization": round(util_entropy / np.log(K), 4),
        "effective_clusters": round(eff, 2),
        "frac_clusters_used": round(frac_used, 4),
        "n_items": int(len(ent)),
    }


def main() -> int:
    """Aggregate anchor stats across checkpoints + A15 ladder metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(D3_DIR / "d3_anchor_analysis.json"))
    args = parser.parse_args()

    out: dict = {"anchor_head_gate_set": {}, "a15_ladder": {}}
    for name, (fname, desc) in CKPTS.items():
        p = D3_DIR / fname
        if not p.exists():
            log(f"skip {name}: {fname} missing")
            continue
        st = anchor_stats(p)
        st["desc"] = desc
        out["anchor_head_gate_set"][name] = st

    for variant in ("k16", "k64", "k128", "none"):
        mp = OUT_DIR / f"d3_anchor_{variant}" / "d3_anchor_metrics.json"
        if not mp.exists():
            continue
        m = json.load(open(mp))
        # k64 baseline = the production verifier_p1_improved run
        if variant == "k64":
            m["note"] = "baseline re-run placeholder; production k64 = verifier_p1_improved"
        out["a15_ladder"][variant] = {
            "gmm_utilization_entropy": m.get("gmm_utilization_entropy"),
            "log_K": m.get("log_K"),
            "gate_metrics": m.get("gate_metrics"),
            "train_seconds": m.get("train_seconds"),
        }
    # production k64 GMM entropy from the training log value (3.9351 EN,
    # recorded in verifier_p1_improved.log); ZH from its gate2 meta.
    out["a15_ladder"]["k64_production_gmm_entropy"] = {
        "en": 3.9351, "source": "outputs/experiments/verifier_p1_improved.log",
    }
    zh_meta = OUT_DIR / "verifier_zh_p1" / "gate2_results.json"
    if zh_meta.exists():
        zm = json.load(open(zh_meta))
        out["a15_ladder"]["k64_production_gmm_entropy"]["zh"] = zm.get("meta", {}).get("gmm_entropy")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    common.write_json(args.output, out)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
