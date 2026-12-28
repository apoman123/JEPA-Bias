"""WS-B follow-up task 1 -- MID-LAYER READOUT (Agent C).

B's layer map (WSB_REPRESENTATION_NOTES.md §5): at M/L the presence signal
peaks in MID layers (0.72-0.73) while the LAST layer -- which the disc head
reads -- decays (0.69-0.73). This task swaps the disc-head input from the
last-layer z_W to the best mid-layer pooled states, at S/M/L, two ways:

A) probe-swap (CPU, existing d3 npz): per-layer linear probes for
   presence (p-vs-rest) and near-miss separability (p-vs-nearmiss on the
   present+nearmiss subset). Descriptive layer map extension; ranks layers
   under B's probe protocol (50/50 seed-0 split, permutation null p95).
B) head retrain (light GPU extraction already cached -> CPU head training):
   retrain the PRODUCTION head architecture (MLP([z_L, e_pos, e_nm, diff])
   -> 256 -> 1) on each layer's truncation-aware pooled states, production
   labels only (include_negatives semantics), then gate-evaluate
   p-vs-rest / p-vs-nearmiss / voice slices / FPR@95TPR. The final-layer
   head under the identical protocol is the in-protocol baseline (its AUC
   vs the production joint-trained disc AUC is the protocol sanity check).

Pre-registered decision rule: a mid layer "wins" at a size when its
head-retrained p-vs-rest AUC exceeds the final-layer head AUC by >= 0.01
(B treats <=0.01 as noise); p-vs-nearmiss is reported alongside (expected
near chance per B's D3.5 -- the ed-1 boundary is representation-level).

Usage (server):
    CUDA_VISIBLE_DEVICES=1 PY=~/JEPA-Bias/.venv-gpu/bin/python
    $PY experiments/wsb_followup_midlayer.py --mode probe-swap \
        --names en_p1 zh_p1 scale_s21 scale_m21 scale_l21
    $PY experiments/wsb_followup_midlayer.py --mode heads --names ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import wsb_followup_common as W
from d3_probe_battery import load_extract, probe_binary

D3_DIR = common.OUT_DIR / "d3_representation"


def mode_probe_swap(names: list[str]) -> dict:
    """Per-layer presence + near-miss probes from the existing d3 npz."""
    report: dict = {"mode": "probe-swap",
                    "protocol": "battery probe_binary (50/50 seed-0 split, "
                                "Adam lr1e-2 wd1e-4 400ep), perm null p95=5 perms"}
    for name in names:
        spec = W.CHECKPOINTS[name]
        zpath = D3_DIR / spec["d3_npz"]
        if not zpath.exists():
            report[name] = {"error": f"missing {zpath}"}
            continue
        feats, meta = load_extract(zpath)
        cls = np.asarray(meta["cls"])
        presence = (cls == "present").astype(int)
        pm = np.isin(cls, ["present", "nearmiss"])
        y_pm = (cls[pm] == "present").astype(int)
        layers = sorted((k for k in feats if k.startswith("win_")),
                        key=lambda k: (0, k) if k == "win_embed"
                        else (1, int(k.replace("win_L", ""))))
        per_layer = {}
        for k in layers:
            X = feats[k]
            r_rest = probe_binary(X, presence, n_perm=5)
            r_nm = probe_binary(X[pm], y_pm, n_perm=5)
            per_layer[k] = {
                "p_vs_rest": {kk: r_rest.get(kk) for kk in
                              ("test_auc", "train_auc", "perm_mean", "n")},
                "p_vs_nearmiss": {kk: r_nm.get(kk) for kk in
                                  ("test_auc", "train_auc", "perm_mean", "n")},
            }
        # best mid layer (exclude final = last in order) by p_vs_rest
        rest_aucs = {k: (per_layer[k]["p_vs_rest"]["test_auc"] or 0.0)
                     for k in layers}
        final_k = layers[-1]
        mids = {k: v for k, v in rest_aucs.items() if k != final_k}
        best_mid = max(mids, key=mids.get) if mids else None
        report[name] = {
            "lang": spec["lang"], "size": spec["size"],
            "final_layer": final_k, "final_p_vs_rest": rest_aucs[final_k],
            "best_mid_layer": best_mid,
            "best_mid_p_vs_rest": mids.get(best_mid),
            "mid_minus_final": (round(mids[best_mid] - rest_aucs[final_k], 4)
                                if best_mid else None),
            "per_layer": per_layer,
        }
        common.log(f"[midlayer probe-swap {name}] final={rest_aucs[final_k]} "
                   f"best_mid={best_mid}:{mids.get(best_mid)}")
    return report


def mode_heads(names: list[str], epochs: int, seed: int) -> dict:
    """Head-retrain on every layer's cached states + gate evaluation."""
    report: dict = {"mode": "heads",
                    "protocol": {"head": "production MLP(d+3*256->256->1)",
                                 "opt": "Adam lr1e-3 wd1e-4 batch256",
                                 "epochs": epochs, "seed": seed,
                                 "labels": "production include_negatives "
                                           "(inserted=1 / synthetic-neg=0)",
                                 "features": "truncation-aware per-layer "
                                             "window pools (score() z_W "
                                             "construction)"}}
    for name in names:
        spec = W.CHECKPOINTS[name]
        d_model = {"S": 192, "M": 384, "L": 768}[spec["size"]]
        tr, meta_t = W.load_wsb_extract(name, "train")
        gt, meta_g = W.load_wsb_extract(name, "gate")
        summary = common.read_json(W.FOLLOWUP_DIR /
                                   f"wsb_extract_{name}_summary.json")
        lkeys = summary["layer_keys"]
        cls = np.asarray(meta_g["cls"])
        voice = np.asarray(meta_g["voice"])
        cross = np.asarray(meta_g["cross_tts"]).astype(bool)
        y_tr = torch.tensor(tr["prod_label"].astype(np.float32))
        epos_tr, enm_tr = tr["tr_eh_pos"], tr["tr_eh_nm"]
        epos_g, enm_g = gt["g_eh_pos"], gt["g_eh_nm"]
        per_layer = {}
        for k in lkeys:
            z_tr, z_g = tr[f"tr_{k}"], gt[f"g_{k}"]
            X_tr = W.head_input(z_tr, epos_tr, enm_tr)
            head, hist = W.train_head(X_tr, y_tr, d_model, seed=seed,
                                      epochs=epochs)
            logits_g = W.head_logits(head, z_g, epos_g, enm_g)
            gm = W.gate_metrics(logits_g, cls, voice, cross)
            per_layer[k] = {
                "gate": gm,
                "train_auc_final": hist["train_auc"][-1]["auc"]
                if hist["train_auc"] else None,
                "loss_final": hist["loss"][-1],
            }
            common.log(f"[midlayer heads {name}/{k}] p_rest={gm['p_vs_rest_auc']}"
                       f" p_nm={gm.get('p_vs_nearmiss_auc')}")
        final_k = lkeys[-1]
        mids = {k: v["gate"]["p_vs_rest_auc"] for k, v in per_layer.items()
                if k != final_k}
        best_mid = max(mids, key=mids.get) if mids else None
        final_auc = per_layer[final_k]["gate"]["p_vs_rest_auc"]
        report[name] = {
            "lang": spec["lang"], "size": spec["size"],
            "final_layer": final_k, "final_head_p_vs_rest": final_auc,
            "best_mid_layer": best_mid,
            "best_mid_p_vs_rest": mids.get(best_mid),
            "mid_minus_final": (round(mids[best_mid] - final_auc, 4)
                                if best_mid is not None else None),
            "mid_wins_ge_0.01": bool(best_mid is not None
                                     and mids[best_mid] - final_auc >= 0.01),
            "per_layer": per_layer,
        }
    return report


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["probe-swap", "heads"], required=True)
    parser.add_argument("--names", nargs="+",
                        default=["en_p1", "zh_p1", "scale_s21",
                                 "scale_m21", "scale_l21"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=str(W.FOLLOWUP_DIR))
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "probe-swap":
        report = mode_probe_swap(args.names)
    else:
        report = mode_heads(args.names, args.epochs, args.seed)
    path = out_dir / f"wsb_midlayer_{args.mode}.json"
    common.write_json(path, report)
    common.log(f"results -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())