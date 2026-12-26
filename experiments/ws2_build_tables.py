"""WS2 analysis: merge v2 + ws2 per-seed results into the S2.1/S2.3/S2.5
tables required by docs/V2_FULL_EXPERIMENT_PROGRAM.md.

Inputs (all seed-scoped, produced by run_v2_core.py / run_ws2_sota.py):

- ``outputs/experiments/v2_core/v2_results_s{seed}__v2.json`` -- the six
  v2 arms for N in {0, 100, 500, 1000} (waves 1-2) and N=2000 (wave 3,
  standard CLI).
- ``outputs/experiments/ws2/ws2_results_s{seed}__ws2.json`` -- the two
  WS2 Tier-1 rerun arms (``lm_shallow_fusion``, ``ctc_ws_gate``).
- ``outputs/experiments/v2_core/gate_metrics__v2.json`` -- v2 gate-level
  precision metrics (AUC / FPR@95TPR / ECE) for S2.3.
- ``outputs/experiments/ws2/ctc_hybrid.json`` -- CTC gate-level metrics.
- ``outputs/experiments/ws2/dvpa_hybrid.json`` -- DVPA (dvpa_conf_gate)
  gate-level metrics (Lin et al., Proc. Interspeech 2025, §2.3 arm).

Outputs (written under ``outputs/experiments/ws2/``):

- ``ws2_s21_tier1_table.{md,csv}`` -- S2.1: Tier-1 rerun arms vs the
  harness base, per N, seed-averaged (mean +/- std over seeds).
- ``ws2_s23_metrics_suite.{md,csv}`` -- S2.3: the full metric suite
  (WER / B-WER / U-WER / anti-context FA / recall / F1 / occurrence-KER)
  plus gate-level precision (FPR@95%TPR / ECE) for every gated arm.
- ``ws2_s25_sweep.{md,csv}`` -- S2.5: the N in {0,100,500,1000,2000}
  distractor sweep, >=3 seeds, with paired-bootstrap 95% CIs on the
  per-item recall / B-WER / U-WER differences for the key contrasts and
  exact McNemar tests on per-item recall hits.
- ``ws2_significance.json`` -- machine-readable significance results.

Honesty rules: missing (seed, N, arm) cells are reported as gaps, never
filled; contrasts involving an arm with no data at a given N are skipped
with a logged reason.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import run_v2_core as v2
import ws2_arms as ws2
from common import OUT_DIR, log

WS2_DIR = OUT_DIR / "ws2"
V2_DIR = v2.V2_DIR

# Full metric suite for the S2.3 tables (KEY_METRICS already carries
# occurrence_ker after the WS2 patch; anti-context = anti_false_accept).
SUITE_METRICS = v2.KEY_METRICS

# Key contrasts for S2.5 significance: the calibrated gate vs the
# strongest Tier-1/2 comparisons at each N.
WS2_CONTRASTS = (
    ("jepa_utt_gate", "ctc_ws_gate"),
    ("jepa_utt_gate", "lm_shallow_fusion"),
    ("ctc_ws_gate", "car_word_gate"),
    ("lm_shallow_fusion", "always_boost"),
    ("jepa_utt_gate", "dvpa_conf_gate"),
    ("dvpa_conf_gate", "ctc_ws_gate"),
)

# Per-item metric series used for paired bootstrap + McNemar.
BOOT_METRICS = ("recall", "b_wer", "u_wer")


def _load_results(seeds: list[int], directory: Path, prefix: str,
                  tag: str) -> dict:
    """Load and index the per-seed result files.

    Args:
        seeds: Seed list.
        directory: Directory holding the per-seed files.
        prefix: File-name prefix (``v2_results_s`` / ``ws2_results_s``).
        tag: Run tag (file suffix before ``.json``).

    Returns:
        Nested dict ``{seed: {n: {arm: block}}}`` (missing files skipped
        with a log line).
    """
    out: dict = {}
    for seed in seeds:
        path = directory / f"{prefix}{seed}__{tag}.json"
        if not path.exists():
            log(f"ws2 tables: MISSING {path.name} (seed {seed})")
            continue
        blob = v2.load_json(path)
        out[seed] = {int(n): arms
                     for n, arms in blob.get("seed_results", {}).items()}
    return out


def _aggregate(results: dict, n: int, arm: str) -> dict | None:
    """Seed-aggregate one (N, arm): mean/std over seeds + per-item series.

    Args:
        results: Nested ``{seed: {n: {arm: block}}}``.
        n: Bias-list size.
        arm: Arm name.

    Returns:
        Dict with ``n_seeds``, per-metric ``{mean, std}``, the per-item
        series meaned across seeds, or None when no seed has the cell.
    """
    blocks = [results[s][n][arm] for s in sorted(results)
              if n in results.get(s, {}) and arm in results[s].get(n, {})]
    if not blocks:
        return None
    agg: dict = {"n_seeds": len(blocks)}
    for m in SUITE_METRICS:
        vals = [float(b[m]) for b in blocks if isinstance(b.get(m), (int, float))]
        if vals:
            agg[m] = {"mean": round(float(np.mean(vals)), 4),
                      "std": round(float(np.std(vals)), 4)}
        else:
            agg[m] = None  # metric absent for this arm (e.g. gate internals)
    pi_keys = blocks[0].get("per_item", {})
    per_item = {}
    for k in pi_keys:
        series = [b["per_item"][k] for b in blocks
                  if len(b.get("per_item", {}).get(k, [])) == len(blocks[0]["per_item"][k])]
        if series and isinstance(series[0][0], (int, float)):
            per_item[k] = [round(float(np.mean(col)), 4) for col in
                           zip(*series)]
    agg["per_item"] = per_item
    return agg


def _fmt(agg: dict | None, m: str) -> str:
    """Format one aggregated metric as 'mean±std' or an em-dash when absent.

    Args:
        agg: Aggregation dict from :func:`_aggregate` (or None).
        m: Metric name.

    Returns:
        Formatted string.
    """
    if not agg or agg.get(m) is None:
        return "—"
    return f"{agg[m]['mean']:.4f}±{agg[m]['std']:.4f}"


def _md_table(header: list[str], rows: list[list]) -> str:
    """Render a markdown table.

    Args:
        header: Column names.
        rows: Row values (strings).

    Returns:
        Markdown string.
    """
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Write a CSV with the given header/rows.

    Args:
        path: Destination.
        header: Column names.
        rows: Row values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main(args: argparse.Namespace) -> int:
    """Build all WS2 tables from the per-seed result files.

    Args:
        args: Parsed CLI args (seeds, n_sweep, target_fprs).

    Returns:
        Exit code 0.
    """
    seeds = list(args.seeds)
    ns = sorted(set(args.n_sweep) | {2000})
    v2_res = _load_results(seeds, V2_DIR, "v2_results_s", args.tag)
    # ws2 result files carry the fixed "__ws2" suffix (written by
    # run_ws2_sota._results_path), independent of the v2 run tag.
    ws2_res = _load_results(seeds, WS2_DIR, "ws2_results_s", "ws2")
    # merged index: seed -> n -> arm -> block
    merged: dict = {}
    for src in (v2_res, ws2_res):
        for s, per_n in src.items():
            merged.setdefault(s, {})
            for n, arms in per_n.items():
                merged[s].setdefault(n, {}).update(arms)

    all_arms = list(v2.ARMS) + list(ws2.ARMS_WS2) + list(ws2.ARMS_DVPA)
    gate_metrics = {}
    gm_path = V2_DIR / f"gate_metrics__{args.tag}.json"
    if gm_path.exists():
        gate_metrics = v2.load_json(gm_path).get("gates", {})
    ctc_metrics = {}
    if ws2.CTC_HYB_PATH.exists():
        ctc_metrics = v2.load_json(ws2.CTC_HYB_PATH).get("metrics", {})
    dvpa_metrics = {}
    if ws2.DVPA_HYB_PATH.exists():
        dvpa_metrics = v2.load_json(ws2.DVPA_HYB_PATH).get("metrics", {})

    # ---- S2.1 Tier-1 table --------------------------------------------
    rows: list[list] = []
    for n in ns:
        for arm in ("no_gate", "always_boost", "lm_shallow_fusion",
                    "ctc_ws_gate", "dvpa_conf_gate", "car_word_gate",
                    "jepa_utt_gate"):
            agg = _aggregate(merged, n, arm)
            if agg is None:
                rows.append([n, arm, "GAP", "", "", "", "", ""])
                continue
            rows.append([
                n, arm, agg["n_seeds"],
                _fmt(agg, "hotword_recall"),
                _fmt(agg, "hotword_f1"),
                _fmt(agg, "b_wer"),
                _fmt(agg, "anti_false_accept"),
                _fmt(agg, "occurrence_ker"),
            ])
    header = ["N", "arm", "seeds", "recall", "F1", "B-WER", "anti-FA",
              "occ-KER"]
    md = _md_table(header, rows)
    (WS2_DIR / "ws2_s21_tier1_table.md").write_text(
        "### S2.1 Tier-1 rerun comparison (unified harness)\n\n" + md + "\n",
        encoding="utf-8")
    _write_csv(WS2_DIR / "ws2_s21_tier1_table.csv", header, rows)
    log(f"S2.1 table -> ws2_s21_tier1_table.{{md,csv}} ({len(rows)} rows)")

    # ---- S2.3 full metrics suite ---------------------------------------
    rows = []
    for n in ns:
        for arm in all_arms:
            agg = _aggregate(merged, n, arm)
            if agg is None:
                continue
            row = [n, arm, agg["n_seeds"]]
            for m in SUITE_METRICS:
                row.append(_fmt(agg, m))
            rows.append(row)
    header = ["N", "arm", "seeds"] + list(SUITE_METRICS)
    md = _md_table(header, rows)
    gate_rows = []
    for name, gm in sorted(gate_metrics.items()):
        gate_rows.append([name, gm.get("auc"), gm.get("fpr_at_95tpr"),
                          gm.get("ece_iso_cv5"), gm.get("ece_platt_cv5")])
    if ctc_metrics:
        gate_rows.append(["ctc_ws (hybrid)", ctc_metrics.get("auc"),
                          ctc_metrics.get("fpr_at_95tpr"),
                          ctc_metrics.get("ece_iso_cv5"),
                          ctc_metrics.get("ece_platt_cv5")])
    if dvpa_metrics:
        gate_rows.append(["dvpa (hybrid)", dvpa_metrics.get("auc"),
                          dvpa_metrics.get("fpr_at_95tpr"),
                          dvpa_metrics.get("ece_iso_cv5"),
                          dvpa_metrics.get("ece_platt_cv5")])
    gate_md = _md_table(["gate", "AUC", "FPR@95TPR", "ECE(iso)",
                         "ECE(platt)"], gate_rows) if gate_rows else "_(no gate metrics yet)_"
    (WS2_DIR / "ws2_s23_metrics_suite.md").write_text(
        "### S2.3 full metrics suite (e2e)\n\n" + md
        + "\n\n### S2.3 gate-level precision\n\n" + gate_md + "\n",
        encoding="utf-8")
    _write_csv(WS2_DIR / "ws2_s23_metrics_suite.csv", header, rows)
    log(f"S2.3 suite -> ws2_s23_metrics_suite.{{md,csv}} "
        f"({len(rows)} arm-rows, {len(gate_rows)} gates)")

    # ---- S2.5 sweep + significance --------------------------------------
    rows = []
    for n in ns:
        for arm in all_arms:
            agg = _aggregate(merged, n, arm)
            if agg is None:
                continue
            rows.append([n, arm, agg["n_seeds"],
                         agg["hotword_recall"]["mean"],
                         agg["hotword_f1"]["mean"],
                         agg["b_wer"]["mean"],
                         agg["u_wer"]["mean"],
                         agg["anti_false_accept"]["mean"]])
    header = ["N", "arm", "seeds", "recall", "f1", "b_wer", "u_wer",
              "anti_fa"]
    _write_csv(WS2_DIR / "ws2_s25_sweep.csv", header, rows)

    significance: dict = {"contrasts": {}, "mcnemar": {}}
    boot_rows: list[list] = []
    mcnemar_rows: list[list] = []
    for n in ns:
        for a_arm, b_arm in WS2_CONTRASTS + tuple(v2.CONTRASTS):
            agg_a = _aggregate(merged, n, a_arm)
            agg_b = _aggregate(merged, n, b_arm)
            key = f"N{n}:{a_arm}_vs_{b_arm}"
            if agg_a is None or agg_b is None:
                significance["contrasts"][key] = {"status": "gap"}
                continue
            pi_a, pi_b = agg_a.get("per_item", {}), agg_b.get("per_item", {})
            entry: dict = {"status": "ok", "n_items": None}
            for m in BOOT_METRICS:
                if m in pi_a and m in pi_b and len(pi_a[m]) == len(pi_b[m]):
                    ci = v2.paired_bootstrap_ci(pi_a[m], pi_b[m])
                    entry[m] = ci
                    boot_rows.append([n, a_arm, b_arm, m,
                                      ci["diff_mean"], ci["ci95"][0],
                                      ci["ci95"][1], ci["n_items"]])
            # McNemar on per-item recall hits (recall > 0.5 = hit)
            if "recall" in pi_a and "recall" in pi_b:
                ra, rb = np.asarray(pi_a["recall"]), np.asarray(pi_b["recall"])
                if len(ra) == len(rb):
                    ha, hb = ra > 0.5, rb > 0.5
                    b_cnt = int((ha & ~hb).sum())
                    c_cnt = int((~ha & hb).sum())
                    p = ws2.mcnemar_exact(b_cnt, c_cnt)
                    entry["mcnemar_recall"] = {
                        "b": b_cnt, "c": c_cnt, "p": round(p, 6)}
                    mcnemar_rows.append([n, a_arm, b_arm, b_cnt, c_cnt,
                                         round(p, 6)])
            significance["contrasts"][key] = entry
    boot_header = ["N", "arm_a", "arm_b", "metric", "diff_mean",
                   "ci95_lo", "ci95_hi", "n_items"]
    _write_csv(WS2_DIR / "ws2_s25_bootstrap.csv", boot_header, boot_rows)
    mcnemar_header = ["N", "arm_a", "arm_b", "b(a-only)", "c(b-only)", "p"]
    _write_csv(WS2_DIR / "ws2_s25_mcnemar.csv", mcnemar_header,
               mcnemar_rows)
    v2.save_json(WS2_DIR / "ws2_significance.json", significance)

    md = _md_table(boot_header, boot_rows) if boot_rows else "_(none yet)_"
    md2 = _md_table(mcnemar_header, mcnemar_rows) if mcnemar_rows else "_(none yet)_"
    (WS2_DIR / "ws2_s25_significance.md").write_text(
        "### S2.5 paired-bootstrap 95% CI (per-item, seed-averaged)\n\n"
        + md + "\n\n### S2.5 exact McNemar on per-item recall hits\n\n"
        + md2 + "\n", encoding="utf-8")
    log(f"S2.5 sweep -> ws2_s25_sweep.csv ({len(rows)} rows); "
        f"significance -> ws2_s25_{{bootstrap,mcnemar}}.csv "
        f"({len(boot_rows)} boot, {len(mcnemar_rows)} mcnemar)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(argparse.Namespace(
        seeds=list(v2.SEEDS_DEFAULT), n_sweep=list(v2.N_SWEEP_DEFAULT),
        target_fprs=[0.01, 0.05], tag="v2")))