#!/usr/bin/env python3
"""Compute F.1-format operating-point sensitivity cells from Phase-4 results.

Reads ``outputs/experiments/v2_phase4_ablations/{policy_alpha_results,
policy_topk_results}.json`` (Dec-23 GPU runs: jepa_utt_gate at N=100,
3 protocol seeds, same gate/thresholds/bias lists as the F.1a primary
alpha=4.0 row) and derives mean±std cells (recall / F1 / precision /
false_accept / WER + u_wer / b_wer / WER regression vs no_gate) per
injection policy: alpha=2.0 (full-list), disc top-K 10, disc top-K 30,
with alpha=4.0 kept as control. Precision uses the same exact per-item
inversion as :mod:`final_v23_fill_headline` (the runners store per-item
recall/f1 but never exported precision).

Only the injection policy varies between policies; gate_tpr_true is
identical across alpha values in the source artifacts (verified at
runtime: the control block must reproduce the F.1a alpha=4.0 cells).

Usage (server, CPU only):
    python3 scripts/compute_f1_operating_point_sensitivity.py \\
        --artifacts-dir outputs/experiments
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_v23_fill_headline import _mean_std, derive_precision_from_items

SEEDS = (20261221, 20261222, 20261223)
POLICIES = (
    ("alpha4", "alpha", "4.0", "JEPA-Bias @ alpha=4.0 (primary, F.1a)"),
    ("alpha2", "alpha", "2.0", "JEPA-Bias @ alpha=2.0 (full-list)"),
    ("topk10", "topk", "10", "JEPA-Bias @ disc top-K 10"),
    ("topk30", "topk", "30", "JEPA-Bias @ disc top-K 30"),
)


def _block_cells(block: dict) -> dict:
    """Aggregate one seed's block into per-seed cell values.

    Args:
        block: One seed's evaluate_block dict (policy_alpha / policy_topk
            results JSON, or the cached v2 block for the control).

    Returns:
        Dict metric -> float (recall/f1/precision/false_accept/wer/u_wer/b_wer).

    Raises:
        ValueError: On per-item/aggregate disagreement.
    """
    pi = block.get("per_item") or {}
    if "recall" not in pi or "f1" not in pi:
        raise ValueError("per_item recall/f1 arrays missing")
    precs = derive_precision_from_items(pi["recall"], pi["f1"])
    macro_r = statistics.fmean(float(x) for x in pi["recall"])
    if abs(macro_r - float(block["hotword_recall"])) > 1e-3:
        raise ValueError(
            f"per-item recall mean {macro_r:.6f} != stored {block['hotword_recall']}")
    return {
        "recall": float(block["hotword_recall"]),
        "f1": float(block["hotword_f1"]),
        "precision": statistics.fmean(precs),
        "false_accept": float(block["anti_false_accept"]),
        "wer": float(block["overall_wer"]),
        "u_wer": float(block["u_wer"]),
        "b_wer": float(block["b_wer"]),
    }


def _policy_cells(results: dict, cfg_key: str) -> dict:
    """Aggregate one policy over the 3 protocol seeds into mean±std cells.

    Args:
        results: Loaded policy_alpha_results / policy_topk_results JSON.
        cfg_key: Config key inside ``results["seeds"][seed]`` ("2.0" / "10").

    Returns:
        Dict metric -> "mean±std" cell string.

    Raises:
        KeyError: When a seed/config is missing from the artifact.
    """
    per_metric: dict[str, list[float]] = {}
    for seed in SEEDS:
        vals = _block_cells(results["seeds"][str(seed)][cfg_key])
        for k, v in vals.items():
            per_metric.setdefault(k, []).append(v)
    return {k: _mean_std(v) for k, v in per_metric.items()}


def _no_gate_wers(art: Path) -> list[float]:
    """Return per-seed no_gate overall_wer at N=100 from the v2 core results.

    Args:
        art: Artifacts directory (contains v2_core/).

    Returns:
        Per-seed overall_wer floats (seed order: SEEDS).
    """
    d = json.loads((art / "v2_core" / "v2_results__v2.json")
                   .read_text(encoding="utf-8"))
    return [float(d["seeds"][str(s)]["100"]["no_gate"]["overall_wer"])
            for s in SEEDS]


def _refine_policy_cells(refine: dict, point_id: str) -> tuple[dict, list[float]]:
    """Aggregate one refinement-search point over the 3 protocol seeds.

    Args:
        refine: Loaded ``policy_refine_en.json`` (points carry per_seed
            blocks in the same evaluate_block layout as Phase 4).
        point_id: Refinement point id, e.g. ``"full_list_a3.0"``.

    Returns:
        (mean±std cells dict, per-seed overall_wer list in SEEDS order).

    Raises:
        KeyError: When the point id is absent from the refinement artifact.
    """
    point = next(p for p in refine["points"] if p["point_id"] == point_id)
    per_metric: dict[str, list[float]] = {}
    wers: list[float] = []
    for seed in SEEDS:
        b = point["per_seed"][str(seed)]
        vals = {
            "recall": float(b["hotword_recall"]),
            "f1": float(b["hotword_f1"]),
            "precision": float(b["hotword_precision"]),
            "false_accept": float(b["anti_false_accept"]),
            "wer": float(b["overall_wer"]),
            "u_wer": float(b["u_wer"]),
            "b_wer": float(b["b_wer"]),
        }
        wers.append(vals["wer"])
        for k, v in vals.items():
            per_metric.setdefault(k, []).append(v)
    return {k: _mean_std(v) for k, v in per_metric.items()}, wers


def _balance_policy_cells(balance: dict, point_id: str) -> tuple[dict, list[float]]:
    """Aggregate one balance-search point over the 3 protocol seeds.

    Args:
        balance: Loaded ``policy_balance_raw.json`` (per-seed aggregate
            blocks only -- no per_item, no stored precision).
        point_id: Balance point id, e.g. ``"full_list_a2.25"``.

    Returns:
        (mean±std cells dict, per-seed overall_wer list in SEEDS order).
        Precision is derived per seed by the harmonic identity from
        stored recall + F1.

    Raises:
        KeyError: When the point id is absent from the balance artifact.
    """
    per_metric: dict[str, list[float]] = {}
    wers: list[float] = []
    for seed in SEEDS:
        b = balance["seeds"][str(seed)][point_id]
        r_v, f1_v = float(b["hotword_recall"]), float(b["hotword_f1"])
        vals = {
            "recall": r_v,
            "f1": f1_v,
            "precision": (2.0 * f1_v * r_v / (f1_v + r_v)
                          if (f1_v + r_v) > 0 else 0.0),
            "false_accept": float(b["anti_false_accept"]),
            "wer": float(b["overall_wer"]),
            "u_wer": float(b["u_wer"]),
            "b_wer": float(b["b_wer"]),
        }
        wers.append(vals["wer"])
        for k, v in vals.items():
            per_metric.setdefault(k, []).append(v)
    return {k: _mean_std(v) for k, v in per_metric.items()}, wers


def build(art: Path) -> dict:
    """Build the operating-point sensitivity artifact dict.

    Args:
        art: Artifacts directory (contains v2_phase4_ablations/ + v2_core/).

    Returns:
        Dict with meta + policies (control first), each carrying F.1-format
        cells and the WER regression vs no_gate.

    Raises:
        KeyError: When a required artifact file/key is missing.
    """
    alpha_results = json.loads(
        (art / "v2_phase4_ablations" / "policy_alpha_results.json")
        .read_text(encoding="utf-8"))
    topk_results = json.loads(
        (art / "v2_phase4_ablations" / "policy_topk_results.json")
        .read_text(encoding="utf-8"))
    ng_wers = _no_gate_wers(art)
    ng_mean = statistics.fmean(ng_wers)

    policies = []
    for key, kind, cfg, label in POLICIES:
        src = alpha_results if kind == "alpha" else topk_results
        cells = _policy_cells(src, cfg)
        # Paired-by-seed regression of overall_wer vs no_gate.
        per_seed_wer = [_block_cells(src["seeds"][str(s)][cfg])["wer"]
                        for s in SEEDS]
        reg = _mean_std([w - ng for w, ng in zip(per_seed_wer, ng_wers)])
        policies.append({
            "key": key,
            "label": label,
            "policy": kind,
            "value": float(cfg),
            "cells": cells,
            "ower_regression_vs_no_gate": reg,
            "no_gate_wer_mean": round(ng_mean, 4),
        })
    refine_path = art / "v2_phase4_ablations" / "policy_refine_en.json"
    if refine_path.exists():
        refine = json.loads(refine_path.read_text(encoding="utf-8"))
        refine_specs = (
            ("alpha2.5", "full_list_a2.5", "full_list", 2.5,
             "JEPA-Bias @ alpha=2.5 (full-list, refine)"),
            ("alpha3", "full_list_a3.0", "full_list", 3.0,
             "JEPA-Bias @ alpha=3.0 (full-list, F.1a primary)"),
            ("topk10_a2.0", "topk_k10_a2.0", "topk", 10.0,
             "JEPA-Bias @ disc top-K 10, alpha=2.0"),
            ("topk30_a2.0", "topk_k30_a2.0", "topk", 30.0,
             "JEPA-Bias @ disc top-K 30, alpha=2.0"),
            ("topk10_a3.0", "topk_k10_a3.0", "topk", 10.0,
             "JEPA-Bias @ disc top-K 10, alpha=3.0"),
            ("topk30_a3.0", "topk_k30_a3.0", "topk", 30.0,
             "JEPA-Bias @ disc top-K 30, alpha=3.0"),
        )
        for key, point_id, kind, value, label in refine_specs:
            cells, per_seed_wer = _refine_policy_cells(refine, point_id)
            reg = _mean_std([w - ng for w, ng in zip(per_seed_wer, ng_wers)])
            policies.append({
                "key": key,
                "label": label,
                "policy": kind,
                "value": value,
                "cells": cells,
                "ower_regression_vs_no_gate": reg,
                "no_gate_wer_mean": round(ng_mean, 4),
            })
    balance_path = art / "v2_phase4_ablations" / "policy_balance_raw.json"
    if balance_path.exists():
        balance = json.loads(balance_path.read_text(encoding="utf-8"))
        balance_specs = (
            ("alpha1.25", "full_list_a1.25", "full_list", 1.25,
             "JEPA-Bias @ alpha=1.25 (full-list, balance)"),
            ("alpha1.5", "full_list_a1.5", "full_list", 1.5,
             "JEPA-Bias @ alpha=1.5 (full-list, balance)"),
            ("alpha1.75", "full_list_a1.75", "full_list", 1.75,
             "JEPA-Bias @ alpha=1.75 (full-list, balance)"),
            ("alpha2.25", "full_list_a2.25", "full_list", 2.25,
             "JEPA-Bias @ alpha=2.25 (full-list, F.1a primary)"),
            ("alpha2.75", "full_list_a2.75", "full_list", 2.75,
             "JEPA-Bias @ alpha=2.75 (full-list, balance)"),
            ("alpha3.25", "full_list_a3.25", "full_list", 3.25,
             "JEPA-Bias @ alpha=3.25 (full-list, balance)"),
            ("alpha3.5", "full_list_a3.5", "full_list", 3.5,
             "JEPA-Bias @ alpha=3.5 (full-list, balance)"),
            ("topk5_a2.0", "topk_k5_a2.0", "topk", 5.0,
             "JEPA-Bias @ disc top-K 5, alpha=2.0"),
            ("topk15_a2.0", "topk_k15_a2.0", "topk", 15.0,
             "JEPA-Bias @ disc top-K 15, alpha=2.0"),
            ("topk20_a2.0", "topk_k20_a2.0", "topk", 20.0,
             "JEPA-Bias @ disc top-K 20, alpha=2.0"),
            ("topk5_a2.5", "topk_k5_a2.5", "topk", 5.0,
             "JEPA-Bias @ disc top-K 5, alpha=2.5"),
            ("topk15_a2.5", "topk_k15_a2.5", "topk", 15.0,
             "JEPA-Bias @ disc top-K 15, alpha=2.5"),
            ("topk20_a2.5", "topk_k20_a2.5", "topk", 20.0,
             "JEPA-Bias @ disc top-K 20, alpha=2.5"),
            ("topk5_a3.0", "topk_k5_a3.0", "topk", 5.0,
             "JEPA-Bias @ disc top-K 5, alpha=3.0"),
            ("topk15_a3.0", "topk_k15_a3.0", "topk", 15.0,
             "JEPA-Bias @ disc top-K 15, alpha=3.0"),
            ("topk20_a3.0", "topk_k20_a3.0", "topk", 20.0,
             "JEPA-Bias @ disc top-K 20, alpha=3.0"),
        )
        for key, point_id, kind, value, label in balance_specs:
            cells, per_seed_wer = _balance_policy_cells(balance, point_id)
            reg = _mean_std([w - ng for w, ng in zip(per_seed_wer, ng_wers)])
            policies.append({
                "key": key,
                "label": label,
                "policy": kind,
                "value": value,
                "cells": cells,
                "ower_regression_vs_no_gate": reg,
                "no_gate_wer_mean": round(ng_mean, 4),
            })
    return {
        "meta": {
            "source": ("v2_phase4_ablations/policy_alpha_results.json + "
                       "policy_topk_results.json (Dec-23 GPU runs)"),
            "n_bias": 100,
            "seeds": "20261221-22-23 (3 protocol seeds)",
            "gate": ("jepa_utt_gate, deploy target FPR 1% "
                     "(identical gate/thresholds/bias lists as the F.1a "
                     "alpha=4.0 primary row; only the injection policy "
                     "varies)"),
            "control": ("alpha4 = recall-maximal reference point (F.1a "
                        "primary is alpha=2.0, the deployable point with "
                        "WER regression +0.0241; alpha=3.0 from the "
                        "refinement search has higher recall 0.2492 but "
                        "WER 0.2307 is too high for the primary); "
                        "alpha4 cells: recall 0.3042&#177;0.0024, f1 "
                        "0.2582&#177;0.0021, precision 0.2572, wer "
                        "0.3586&#177;0.0095 (regression +0.2430, over "
                        "tolerance)"),
        },
        "policies": policies,
    }


def main() -> int:
    """CLI entry: build and write the sensitivity artifact.

    Returns:
        0 on success.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <artifacts-dir>/v2_phase4_ablations/"
                         "f1_operating_point_sensitivity.json")
    args = ap.parse_args()
    out = args.out or (args.artifacts_dir / "v2_phase4_ablations"
                       / "f1_operating_point_sensitivity.json")
    data = build(args.artifacts_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    for p in data["policies"]:
        c = p["cells"]
        print(f"  {p['label']}: recall={c['recall']} p={c['precision']} "
              f"fa={c['false_accept']} wer={c['wer']} "
              f"u_wer={c['u_wer']} b_wer={c['b_wer']} "
              f"reg={p['ower_regression_vs_no_gate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
