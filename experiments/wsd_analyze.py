"""WS-D D2.4/D2.6: aggregate the scaling-ladder runs into curves + verdict.

Scans ``outputs/experiments/verifier_scale_*/`` (gate2_results.json +
history.json), groups by (lineage, size, init, track), reports mean±std over
seeds for the gate2 metric family and the training-cost family, writes
``wsd_scaling_curves.{json,md}``, and applies the pre-registered D1.5
criteria to the primary comparison (ZH L vs ZH S, random-init, Track A).

Also folds in the reused ws4_gate_960h_s* EN init-axis runs (D1.6 inventory).

Usage (server):
    .venv-gpu/bin/python experiments/wsd_analyze.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import OUT_DIR, log
from jepa_bias.eval.verifier_eval import roc_auc

# run-dir name -> (lineage, size, init, track/axis)
PAT = re.compile(
    r"verifier_scale_(?:en_|zh_)?(?P<size>[sml])__(?P<init>random|pre960h|patch1)"
    r"(?:__(?P<axis>[A-Za-z0-9_]+))?__s(?P<seed>\d+)$"
)
WS4 = {  # reused EN 960h-init S runs (D1.6 inventory)
    20261221: "ws4_gate_960h_s20261221",
    20261222: "ws4_gate_960h_s20261222",
    20261223: "ws4_gate_960h_s20261223",
}

METRICS_GATE = [
    ("disc_pvr", lambda g: g["modeb"]["present_vs_rest_disc_logit"]),
    ("disc_pvn", lambda g: g["modeb"]["present_vs_nearmiss_disc_logit"]),
    ("s_pvr", lambda g: g["modeb"]["present_vs_rest_s"]),
    ("s_pvn", lambda g: g["modeb"]["present_vs_nearmiss_s"]),
    ("s_contrast_pvr", lambda g: g["modeb"].get("present_vs_rest_s_contrast")),
    ("auc_s", lambda g: g["verifier"]["auc"]),
    ("fpr95", lambda g: g["verifier"].get("fpr_at_95tpr")),
    ("sep", lambda g: g["verifier"].get("separation")),
    ("ece_iso", lambda g: g["calibration"].get("ece_isotonic")),
    ("ece_platt", lambda g: g["calibration"].get("ece_platt")),
    ("car_auc", lambda g: g["car_baseline"]["auc"]),
    # cross-TTS guard (follow-up 3, 2026-12-28): nuisance-leakage check —
    # separation on the held-out-TTS slice vs train-voice slice.
    ("sep_cross_tts", lambda g: g["calibration"].get("separation_cross_tts")),
    ("sep_train_voices", lambda g: g["calibration"].get("separation_train_voices")),
]
METRICS_COST = [
    ("train_seconds", lambda h: h.get("train_seconds")),
    ("peak_vram_mb", lambda h: h.get("peak_vram_mb")),
    ("steps_to_best_val", lambda h: h.get("steps_to_best_val_auc")),
    ("n_params_M", lambda h: h.get("n_params", 0) / 1e6),
]


def modea_auc(run_dir: Path):
    """ModeA proxy: AUC of the raw residual r_a (present-vs-rest) from npz.

    D1.5 requires "no ModeA regression" across the ladder; r_a is the Mode A
    presence signal (predictor residual vs the true-word embedding).

    Args:
        run_dir: A verifier run directory containing gate2_scores.npz.

    Returns:
        AUC float or None when the npz/keys are missing.
    """
    p = run_dir / "gate2_scores.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    if "r_a" not in z or "labels" not in z:
        return None
    labels = np.asarray(z["labels"])
    if len(np.unique(labels)) < 2:
        return None
    return round(float(roc_auc(np.asarray(z["r_a"], dtype=float), labels)), 4)


def mean_std(vals: list) -> dict:
    """Mean ± std of a list of floats (None-safe).

    Args:
        vals: Numeric values (None entries skipped).

    Returns:
        {"mean":, "std":, "n":} dict (std = sample std, 0.0 for n=1).
    """
    x = np.asarray([v for v in vals if v is not None], dtype=float)
    if len(x) == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": round(float(x.mean()), 4),
            "std": round(float(x.std(ddof=1)) if len(x) > 1 else 0.0, 4),
            "n": int(len(x))}


def collect() -> dict:
    """Scan run dirs and group metrics by (lineage, size, init, axis).

    Returns:
        Nested dict group -> {metric: mean_std} + seeds list.
    """
    groups: dict = {}
    for d in sorted(OUT_DIR.glob("verifier_scale_*")):
        m = PAT.match(d.name)
        if not m:
            continue
        if not (d / "gate2_results.json").exists():
            continue  # run in flight or eval not written yet
        lineage = "en" if "_en_" in d.name or d.name.startswith("verifier_scale_en_") else "zh"
        init = m.group("init")
        axis = m.group("axis") or "trackA"
        if init == "patch1":  # resolution-axis runs: init was random, axis=patch1
            init, axis = "random", "patch1"
        key = (lineage, m.group("size"), init, axis)
        g = json.loads((d / "gate2_results.json").read_text())
        h = json.loads((d / "history.json").read_text()) if (d / "history.json").exists() else {}
        row = groups.setdefault(key, {"metrics": {}, "cost": {}, "seeds": [],
                                      "dirs": []})
        row["seeds"].append(m.group("seed"))
        row["dirs"].append(str(d))
        for name, fn in METRICS_GATE:
            try:
                v = fn(g)
            except (KeyError, TypeError):
                v = None
            row["metrics"].setdefault(name, []).append(v)
        row["metrics"].setdefault("modea_r_a_pvr", []).append(modea_auc(d))
        for name, fn in METRICS_COST:
            row["cost"].setdefault(name, []).append(fn(h))
    # reused ws4 EN 960h-init runs
    for seed, dirname in WS4.items():
        d = OUT_DIR / dirname
        if not (d / "gate2_results.json").exists():
            continue
        key = ("en", "s", "pre960h", "ws4-reuse")
        g = json.loads((d / "gate2_results.json").read_text())
        h = json.loads((d / "history.json").read_text()) if (d / "history.json").exists() else {}
        row = groups.setdefault(key, {"metrics": {}, "cost": {}, "seeds": [],
                                      "dirs": []})
        row["seeds"].append(str(seed))
        row["dirs"].append(str(d))
        for name, fn in METRICS_GATE:
            try:
                v = fn(g)
            except (KeyError, TypeError):
                v = None
            row["metrics"].setdefault(name, []).append(v)
        row["metrics"].setdefault("modea_r_a_pvr", []).append(modea_auc(d))
        for name, fn in METRICS_COST:
            row["cost"].setdefault(name, []).append(fn(h))
    out = {}
    for key, row in groups.items():
        lineage, size, init, axis = key
        out["|".join(key)] = {
            "lineage": lineage, "size": size, "init": init, "axis": axis,
            "seeds": sorted(row["seeds"]),
            "metrics": {n: mean_std(v) for n, v in row["metrics"].items()},
            "cost": {n: mean_std(v) for n, v in row["cost"].items()},
        }
    return out


def delta(a: dict | None, b: dict | None) -> dict | None:
    """Mean delta b - a with per-seed-pair fallback summary.

    Args:
        a: mean_std dict for the baseline group metric.
        b: mean_std dict for the comparison group metric.

    Returns:
        {"delta_mean":, "ci_overlap":} or None if inputs missing.
    """
    if not a or not b or a["mean"] is None or b["mean"] is None:
        return None
    d = b["mean"] - a["mean"]
    # plateau heuristic: |delta| within the pooled mean±std bands (3-seed CI
    # approximation: mean ± std/sqrt(n) would be tighter; std bands are the
    # conservative read registered in notes §5)
    overlap = abs(d) <= (a["std"] + b["std"])
    return {"delta_mean": round(d, 4), "within_3seed_bands": bool(overlap)}


def load_harness(tag_s: str = "wsdS1", tag_l: str = "wsdL1") -> dict:
    """Load the harness gate-eval cells (fresh-tag re-scores) if present.

    Args:
        tag_s: tag of the S-cell gate-eval run.
        tag_l: tag of the L-cell gate-eval run.

    Returns:
        {"n100_auc": {"S":, "L":}, "n100_fpr95": {...}, "n100_ece_iso": {...}}
        (missing cells -> None).
    """
    base = OUT_DIR / "v2_ws3_bilingual"
    out = {"n100_auc": {}, "n100_fpr95": {}, "n100_ece_iso": {}}
    for cell, tag in (("S", tag_s), ("L", tag_l)):
        p = base / f"gate_metrics__{tag}.json"
        if not p.exists():
            continue
        g = json.loads(p.read_text())["gates"].get("jepa_utt_n100", {})
        out["n100_auc"][cell] = g.get("auc")
        out["n100_fpr95"][cell] = g.get("fpr_at_95tpr")
        out["n100_ece_iso"][cell] = g.get("ece_iso_cv5")
    return out


def load_d1probe(base: Path | None = None) -> dict:
    """Source the D1-probe ed-2 delta from diagnose_modeb artifacts (F3).

    Scans ``<base>/diagnose_modeb_wsd*/diagnose_modeb_results.json`` and
    identifies the EN random-init S/L cells by ``meta.checkpoint``
    (``verifier_scale_en_{s,l}__random__``), reading
    ``D1_encoder_probe.ed2.probe_test_auc_present_vs_nearmiss``.

    Returns:
        {\"S\":, \"L\":, \"delta\":, \"sources\": {...}} with ``None`` values
        (and ``status: \"uncomputed\"``) when either cell is missing — the
        criterion is then reported as uncomputed, never hard-coded.
    """
    base = base or OUT_DIR
    found: dict[str, dict] = {}
    for d in sorted(base.glob("diagnose_modeb_wsd*")):
        report_path = d / "diagnose_modeb_results.json"
        if not report_path.exists():
            continue
        try:
            report = json.loads(report_path.read_text())
            ckpt = str(report.get("meta", {}).get("checkpoint", ""))
            auc = report["D1_encoder_probe"]["ed2"][
                "probe_test_auc_present_vs_nearmiss"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if auc is None:
            continue
        for cell, marker in (("S", "verifier_scale_en_s__random__"),
                             ("L", "verifier_scale_en_l__random__")):
            if marker in ckpt:
                found[cell] = {"auc": float(auc), "source": str(report_path),
                               "checkpoint": ckpt}
    s, l = found.get("S"), found.get("L")
    if s and l:
        return {"S": s["auc"], "L": l["auc"],
                "delta": round(l["auc"] - s["auc"], 4),
                "sources": found, "status": "computed"}
    return {"S": s["auc"] if s else None, "L": l["auc"] if l else None,
            "delta": None, "sources": found, "status": "uncomputed"}


def verdict(groups: dict, tag_s: str = "wsdS1-fix", tag_l: str = "wsdL1-s21") -> dict:
    """Apply the pre-registered D1.5 criteria to ZH L vs ZH S (Track A).

    Args:
        groups: Output of :func:`collect`.

    Returns:
        Verdict dict (criterion deltas + holds/plateau/negative call).
    """
    s = groups.get("zh|s|random|trackA")
    l = groups.get("zh|l|random|trackA")
    if not s or not l:
        return {"error": "zh S or L Track-A group missing"}
    # size x init interaction (overnight follow-up): 960h-init minus random
    # at each size — does the pretrain data help MORE at larger sizes?
    init_interaction = {}
    for size in ("s", "m", "l"):
        rnd = groups.get(f"zh|{size}|random|trackA")
        pre = groups.get(f"zh|{size}|pre960h|trackA")
        if rnd and pre:
            init_interaction[size] = {
                "disc_pvr": delta(rnd["metrics"].get("disc_pvr"),
                                  pre["metrics"].get("disc_pvr")),
                "s_pvr": delta(rnd["metrics"].get("s_pvr"),
                               pre["metrics"].get("s_pvr")),
                "n_pre": pre["metrics"].get("disc_pvr", {}).get("n"),
            }
    d_disc = delta(s["metrics"].get("disc_pvr"), l["metrics"].get("disc_pvr"))
    d_s = delta(s["metrics"].get("s_pvr"), l["metrics"].get("s_pvr"))
    d_modea = delta(s["metrics"].get("modea_r_a_pvr"), l["metrics"].get("modea_r_a_pvr"))
    ece_l = l["metrics"].get("ece_iso", {}).get("mean")
    calls = {}
    calls["disc_pvr_delta"] = d_disc
    calls["disc_pvr_criterion_>=+0.01"] = bool(
        d_disc and d_disc["delta_mean"] >= 0.01)
    calls["s_pvr_delta"] = d_s
    calls["modea_r_a_pvr_delta"] = d_modea
    calls["modea_no_regression(>=-0.01)"] = bool(
        d_modea and d_modea["delta_mean"] >= -0.01)
    calls["ece_iso_L_lt_0.05"] = bool(ece_l is not None and ece_l < 0.05)
    # harness criterion (D1.4c cells, fresh-tag re-scores): jepa_utt_n100 AUC
    h = load_harness(tag_s, tag_l)
    h_auc_s = h["n100_auc"].get("S")
    h_auc_l = h["n100_auc"].get("L")
    h_delta = (round(h_auc_l - h_auc_s, 4)
               if h_auc_s is not None and h_auc_l is not None else None)
    calls["harness_n100_auc"] = {"S": h_auc_s, "L": h_auc_l,
                                 "cells": "single checkpoint/seed each"}
    calls["harness_delta"] = h_delta
    calls["harness_criterion_>=+0.005"] = bool(
        h_delta is not None and h_delta >= 0.005)
    # harness ECE cells are reported in notes (not a registered gate branch)
    calls["harness_ece_iso"] = {"S": h["n100_ece_iso"].get("S"),
                                "L": h["n100_ece_iso"].get("L")}
    # D1-probe criterion (EN lineage, 1 seed each): sourced from the
    # diagnose_modeb artifacts when present, else uncomputed (F3).
    probe = load_d1probe()
    calls["d1probe_ed2_auc"] = {"S": probe["S"], "L": probe["L"]}
    calls["d1probe_ed2_delta"] = probe["delta"]
    calls["d1probe_status"] = probe["status"]
    calls["d1probe_sources"] = probe["sources"]
    calls["d1probe_criterion_>=+0.03"] = bool(
        probe["delta"] is not None and probe["delta"] >= 0.03)
    any_criterion = bool(calls["disc_pvr_criterion_>=+0.01"]
                         or calls["harness_criterion_>=+0.005"]
                         or calls["d1probe_criterion_>=+0.03"])
    gates_ok = bool(calls["ece_iso_L_lt_0.05"]
                    and calls["modea_no_regression(>=-0.01)"])
    holds = any_criterion and gates_ok
    all_within = all(
        d and d["within_3seed_bands"] for d in (d_disc, d_s, d_modea) if d)
    if holds:
        met = [n for n, k in (("disc", "disc_pvr_criterion_>=+0.01"),
                              ("harness", "harness_criterion_>=+0.005"),
                              ("d1probe", "d1probe_criterion_>=+0.03")) if calls[k]]
        call = (f"HOLDS via registered OR-branch(es): {met} — gates (ECE iso, "
                f"ModeA) pass; harness cells are single-seed, see notes §6.5 "
                f"caveats (3-seed item-level gate2 remains flat)")
    elif all_within and d_disc and d_s:
        call = "PLATEAU"
    elif d_disc and d_disc["delta_mean"] < -0.01:
        call = "NEGATIVE"
    else:
        call = "PLATEAU (criteria inconclusive)"
    return {"comparison": "zh L vs zh S, random-init, Track A (batch8x4000)",
            "criteria": calls, "call_partial": call,
            "init_interaction_zh_960h_minus_random": init_interaction,
            "note": "full verdict combines disc/harness/D1-probe criteria + "
                    "ModeA-regression check (see WSB_SCALING_NOTES.md §6.5)"}


def main() -> int:
    """Collect, aggregate, write curves + verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=str,
                        default=str(OUT_DIR / "wsd_scaling_curves.json"))
    parser.add_argument("--output-md", type=str,
                        default=str(OUT_DIR / "wsd_scaling_curves.md"))
    parser.add_argument("--harness-tag-s", default="wsdS1-fix")
    parser.add_argument("--harness-tag-l", default="wsdL1-s21")
    args = parser.parse_args()

    groups = collect()
    v = verdict(groups, tag_s=args.harness_tag_s, tag_l=args.harness_tag_l)
    payload = {"groups": groups, "verdict_partial": v}
    common.write_json(args.output_json, payload)

    lines = ["# WS-D scaling curves (auto-generated by experiments/wsd_analyze.py)", ""]
    lines.append("| group | seeds | disc_pvr | disc_pvn | s_pvr | s_pvn | modea_r_a | ece_iso | sep | sep_xTTS | sep_trainV | fpr95 | "
                 "train_s | vram_MB | params_M |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(groups):
        g = groups[key]
        def fmt(name, table):
            ms = table.get(name, {})
            if ms.get("mean") is None:
                return "-"
            return f"{ms['mean']:.4f}±{ms['std']:.4f}" if ms.get("std") else f"{ms['mean']:.4f}"
        lines.append(
            f"| {key} | {','.join(g['seeds'])} | {fmt('disc_pvr', g['metrics'])} "
            f"| {fmt('disc_pvn', g['metrics'])} | {fmt('s_pvr', g['metrics'])} "
            f"| {fmt('s_pvn', g['metrics'])} | {fmt('modea_r_a_pvr', g['metrics'])} "
            f"| {fmt('ece_iso', g['metrics'])} "
            f"| {fmt('sep', g['metrics'])} | {fmt('sep_cross_tts', g['metrics'])} "
            f"| {fmt('sep_train_voices', g['metrics'])} | {fmt('fpr95', g['metrics'])} "
            f"| {fmt('train_seconds', g['cost'])} | {fmt('peak_vram_mb', g['cost'])} "
            f"| {fmt('n_params_M', g['cost'])} |")
    lines.append("")
    lines.append("## Partial verdict (D1.5, disc criterion + ECE gate)")
    lines.append("```json")
    lines.append(json.dumps(v, indent=2, ensure_ascii=False))
    lines.append("```")
    Path(args.output_md).write_text("\n".join(lines), encoding="utf-8")
    log(f"curves -> {args.output_json}\nmd -> {args.output_md}")
    print(json.dumps(v, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())