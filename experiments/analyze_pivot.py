"""Analyze pivot E2E results: headline table, CIs, gate diagnostics.

Reads ``outputs/experiments/pivot_e2e/pivot_results__<tag>.json`` (plus the
score caches for the saturation diagnostic) and writes:

- ``pivot_analysis.json``  machine-readable analysis (tables + CIs)
- ``pivot_summary.md``     human-readable summary (parent's tables/figures)

Usage:
    python experiments/analyze_pivot.py --tag s3 [--seed 20261221]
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

PIVOT_DIR = OUT_DIR / "pivot_e2e"
METRIC_ORDER = (
    "hotword_recall", "hotword_f1", "b_wer", "u_wer", "pos_background_wer",
    "anti_false_accept", "anti_background_wer", "overall_wer",
    "gate_tpr_true", "gate_fpr_cand_pos", "gate_fpr_cand_anti",
)


def load_results(tag: str) -> dict:
    """Load the pivot results JSON for a tag.

    Args:
        tag: Tag suffix ("" for the untagged run).

    Returns:
        Parsed results dict.
    """
    suffix = f"__{tag}" if tag else ""
    path = PIVOT_DIR / f"pivot_results{suffix}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def headline_table(results: dict, n_bias: str) -> dict:
    """Method x metric mean+-std across seeds for one N block.

    Args:
        results: Parsed results dict.
        n_bias: N block key (string).

    Returns:
        Dict method -> metric -> {"mean", "std", "n_seeds"}.
    """
    table: dict = {}
    for seed_s, n_block in results.get("seeds", {}).items():
        if n_bias not in n_block:
            continue
        for method, block in n_block[n_bias].items():
            table.setdefault(method, {})
            for k, v in block.items():
                if k in ("method", "per_item", "band_stats", "utt_detect",
                         "pos_offset_diag", "n_pos", "n_anti") or isinstance(v, (dict, list)):
                    continue
                table[method].setdefault(k, []).append(float(v))
    out = {}
    for method, metrics in table.items():
        out[method] = {
            k: {"mean": round(float(np.mean(v)), 4),
                "std": round(float(np.std(v)), 4), "n_seeds": len(v)}
            for k, v in metrics.items()
        }
    return out


def bootstrap_ci_paired(
    a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0,
) -> tuple[float, float, float]:
    """Paired item-level bootstrap CI for mean(a) - mean(b).

    Args:
        a: Per-item metric values, method A.
        b: Per-item metric values, method B (same items, same order).
        n_boot: Bootstrap resamples.
        seed: RNG seed.

    Returns:
        Tuple (mean difference, ci_lo, ci_hi) at 95%.
    """
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    diff = float(a_arr.mean() - b_arr.mean())
    rng = np.random.default_rng(seed)
    n = len(a_arr)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = a_arr[idx].mean() - b_arr[idx].mean()
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return diff, float(lo), float(hi)


def saturation_diagnostic(tag: str, seed: int, n_bias: int) -> dict:
    """Word-level gate diagnostic from the e2e score cache.

    Computes the frac-at-saturation of true-word vs distractor scores on pos
    audio and of all candidates on anti audio -- the insertion-artifact
    evidence for why the word-level gate degenerates.

    Args:
        tag: Tag suffix of the run.
        seed: Run seed.
        n_bias: Bias-list size.

    Returns:
        Dict with frac@1.0 statistics (empty when the cache is missing).
    """
    suffix = f"__{tag}" if tag else ""
    out: dict = {}
    for set_name in ("pos", "anti"):
        path = PIVOT_DIR / "cache" / f"e2e_scores_s{seed}_n{n_bias}{suffix}_{set_name}.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            blob = json.load(f)
        rows = [np.asarray(r) for r in blob["disc"]]
        if set_name == "pos":
            true_s = np.asarray([r[0] for r in rows if len(r)])
            distr_rows = [r[1:] for r in rows if len(r) > 1]
            if not distr_rows:
                continue  # N=0 lists carry no distractors
            distr_s = np.asarray([v for r in distr_rows for v in r])
            wins = sum(
                1 for r in rows if len(r) > 1 and r[0] >= r[1:].max() - 1e-9
            )
            out["pos"] = {
                "n_items": len(rows),
                "true_frac_at_1": round(float((true_s >= 0.9999).mean()), 4),
                "distractor_frac_at_1": round(float((distr_s >= 0.9999).mean()), 4),
                "true_ge_max_distractor_items": wins,
                "true_ge_max_distractor_frac": round(wins / max(1, len(rows)), 4),
            }
        else:
            all_s = np.asarray([v for r in rows for v in r])
            out["anti"] = {
                "n_items": len(rows),
                "all_frac_at_1": round(float((all_s >= 0.9999).mean()), 4),
                "mean": round(float(all_s.mean()), 4),
            }
    return out


def main() -> int:
    """Run the analysis and write JSON + markdown artifacts.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="s3")
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()

    results = load_results(args.tag)
    seeds = results["meta"]["seeds"]
    n_sweep = results["meta"]["n_sweep"]
    analysis: dict = {
        "meta": {"tag": args.tag, "seeds": seeds, "n_sweep": n_sweep,
                 "alpha_gate": results.get("alpha_gate"),
                 "gate_fpr": results["meta"].get("gate_fpr")},
        "protocol": results.get("protocol"),
        "calibration": results.get("calibration"),
        "hybrid": results.get("hybrid"),
        "tables": {},
        "contrasts": {},
        "saturation": {},
    }

    # headline tables per N
    for n in n_sweep:
        analysis["tables"][str(n)] = headline_table(results, str(n))

    # paired bootstrap CIs (single seed, pos-side per-item metrics)
    seed_s = str(args.seed)
    if seed_s in results.get("seeds", {}):
        for n in n_sweep:
            n_block = results["seeds"][seed_s].get(str(n))
            if not n_block:
                continue
            contrasts = {}
            for base in ("b0_no_bias", "b1_always_boost"):
                if base not in n_block:
                    continue
                for meth in ("b3_modea_gate", "b3u_modea_utt", "b4_gate_lm", "b5_utt_lm"):
                    if meth not in n_block:
                        continue
                    for metric in ("recall", "f1", "b_wer"):
                        a = n_block[meth]["per_item"].get(metric)
                        b = n_block[base]["per_item"].get(metric)
                        if a is None or b is None:
                            continue
                        diff, lo, hi = bootstrap_ci_paired(a, b)
                        contrasts[f"{meth}_vs_{base}_{metric}"] = {
                            "diff": round(diff, 4),
                            "ci95": [round(lo, 4), round(hi, 4)],
                            "significant": bool(lo > 0 or hi < 0),
                        }
            analysis["contrasts"][f"seed{seed_s}_n{n}"] = contrasts

    # saturation diagnostic (largest available N -- N=0 lists carry no
    # distractors, so the word-level diagnostic is only defined for N >= 1)
    for n in sorted(n_sweep, reverse=True):
        sat = saturation_diagnostic(args.tag, args.seed, n)
        if sat and sat.get("pos", {}).get("distractor_frac_at_1") is not None:
            analysis["saturation"][str(n)] = sat
            break

    out_json = PIVOT_DIR / f"pivot_analysis__{args.tag}.json" if args.tag else PIVOT_DIR / "pivot_analysis.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    log(f"analysis -> {out_json}")

    # markdown summary
    lines = [f"# Pivot E2E analysis (tag={args.tag})", ""]
    cal = analysis.get("calibration") or {}
    if cal.get("pivot_cal_e2elen"):
        c = cal["pivot_cal_e2elen"]
        lines += [
            "## Calibration (pivot_cal, e2e-length, gate words)",
            f"- disc-head sliding score present-vs-absent: AUC {c['auc']}, "
            f"ECE(iso, 5-fold CV) {c['ece_iso_cv5']}, ECE(platt) {c['ece_platt_cv5']}",
        ]
        for a, op in c["operating_points"].items():
            lines.append(
                f"- target FPR {a}: thr_raw {op['threshold_raw']:.4f} "
                f"(prob {op['threshold_prob_iso']:.3f}), TPR {op['tpr']}, FPR {op['fpr']}"
            )
    hyb = analysis.get("hybrid") or {}
    if hyb.get("utt_gate"):
        ug = hyb["utt_gate"]
        lines += [
            "",
            "## Utterance-level gate (insertion detection)",
            f"- AUC {ug['auc']} (statistic: {ug['statistic']})",
        ]
        for a, op in ug["operating_points"].items():
            lines.append(
                f"- target FPR {a}: tau_utt {op['tau_utt_raw']:.4f}, "
                f"TPR {op['tpr']}, FPR {op['fpr']}"
            )
    if hyb.get("utt_lm_select"):
        u = hyb["utt_lm_select"]
        lines.append(
            f"- utt+LM word selection: theta* {u['theta_best']} "
            f"(cal F1 {u['f1']}, TPR {u['tpr']}, precision {u['precision']})"
        )
    for n, table in analysis["tables"].items():
        lines += ["", f"## Headline table (N={n}, mean+-std over seeds)", ""]
        cols = [m for m in METRIC_ORDER if any(m in table[meth] for meth in table)]
        lines.append("| method | " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * (len(cols) + 1))
        for method in table:
            row = [method]
            for m in cols:
                if m in table[method]:
                    v = table[method][m]
                    row.append(f"{v['mean']:.3f}±{v['std']:.3f}" if v["n_seeds"] > 1 else f"{v['mean']:.3f}")
                else:
                    row.append("—")
            lines.append("| " + " | ".join(row) + " |")
    if analysis["saturation"]:
        n_k, sat = next(iter(analysis["saturation"].items()))
        lines += ["", f"## Word-level gate saturation diagnostic (N={n_k})", ""]
        if "pos" in sat:
            p = sat["pos"]
            lines += [
                f"- pos audio: true-word frac@1.0 {p['true_frac_at_1']} vs "
                f"distractors {p['distractor_frac_at_1']}",
                f"- true word >= max distractor: {p['true_ge_max_distractor_items']}/{p['n_items']} "
                f"({p['true_ge_max_distractor_frac']})",
            ]
        if "anti" in sat:
            a = sat["anti"]
            lines.append(f"- anti audio: all candidates frac@1.0 {a['all_frac_at_1']} (mean {a['mean']})")
    md_path = PIVOT_DIR / (f"pivot_summary__{args.tag}.md" if args.tag else "pivot_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"summary -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())