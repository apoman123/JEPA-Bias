"""Experiment-B analysis: present-vs-nearmiss AUC comparison + ED stratification.

Compares gate-set discriminative scores across trained runs:

- the experiment-B head trained on present-vs-NEARMISS over REAL w'-inserted
  audio (``train_nm``; the Mode B data-limitation test),
- the clean absent-negative baseline (``train_nm_abs``),
- the Phase-1a head trained on present-vs-ABSENT negatives
  (``verifier_p1_improved``; known reference pv-nearmiss 0.4967).

For every run and every score array in ``gate2_scores.npz`` (s / disc_logit /
s_contrast) it reports: overall present-vs-rest AUC, present-vs-nearmiss AUC
(the Mode B acceptance metric), phoneme-ED-stratified present-vs-nearmiss AUC
(ed-1 vs ed-2, CMU dict via :mod:`g2p_cmudict`, strata convention mirrors
``diagnose_modeb.py`` D3), the cross-TTS hold-out slice, and the pooled-sigma
separation of the present-vs-nearmiss subset.

Diagnosis thresholds (pre-registered in the experiment-B task):
- pv-nm AUC >= ~0.58-0.60 -> near-miss discrimination IS learnable with
  proper data (Phase 1a failure was a DATA limitation);
- pv-nm AUC ~0.50-0.55    -> RC1 confirmed fundamental (acoustic equivalence
  of ed-1/ed-2 near-misses), justifying the Mode A + LM-disambiguation pivot.

Usage:
    python experiments/analyze_expB.py \
        --result-dir outputs/experiments/expB_nearmiss \
        --result-dir outputs/experiments/expB_absent_baseline \
        --result-dir outputs/experiments/verifier_p1_improved
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import DATA_DIR, log
from diagnose_modeb import ED_STRATA, phoneme_ed
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p
from prever_bias.eval.verifier_eval import roc_auc, score_separation

SCORE_KEYS = ("s", "disc_logit", "s_contrast")

# Reference points (Phase 1a, verifier_p1_improved / random chance).
REFERENCE = {
    "phase1a_absent_trained_disc_pv_nm": 0.4967,
    "random_chance": 0.50,
    "learnable_threshold_low": 0.58,
    "rc1_confirmed_threshold_high": 0.55,
}


def _r(x: float | None) -> float | None:
    """Round a float for the report (None-safe).

    Args:
        x: Value to round.

    Returns:
        Rounded value or None.
    """
    return None if x is None else round(float(x), 4)


def _safe_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """ROC AUC when both classes are present, else None.

    Args:
        scores: Per-item scores.
        labels: Per-item binary labels.

    Returns:
        AUC or None when a class is missing.
    """
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc(scores, labels))


def permutation_baseline(
    scores: np.ndarray, labels: np.ndarray, n_perm: int = 200, seed: int = 0
) -> dict:
    """Label-permutation null for an AUC (D2 convention: real AUC must
    exceed the null p95 to count as signal).

    Args:
        scores: Per-item scores (pv-nearmiss subset).
        labels: Per-item binary labels (present=1).
        n_perm: Number of label permutations.
        seed: RNG seed.

    Returns:
        Dict with null mean / p95 and the two-sided-ish p-value (fraction
        of permutations whose AUC >= the real AUC).
    """
    real = _safe_auc(scores, labels)
    if real is None:
        return {"null_mean": None, "null_p95": None, "p_value": None}
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        lp = rng.permutation(labels)
        if len(np.unique(lp)) == 2:
            null.append(roc_auc(scores, lp))
    null = np.asarray(null)
    return {
        "null_mean": round(float(null.mean()), 4),
        "null_p95": round(float(np.percentile(null, 95)), 4),
        "p_value": round(float((null >= real).mean()), 4),
    }


def analyze_run(
    result_dir: Path,
    gate_items: list[dict],
    ed_arr: np.ndarray,
    cross_tts: np.ndarray,
) -> dict:
    """Compute the experiment-B metric table for one trained run.

    Args:
        result_dir: Output dir holding gate2_scores.npz (+ gate2_results.json).
        gate_items: Gate-set meta dicts (class / word / nm_word / cross_tts).
        ed_arr: Per-gate-item phoneme edit distance (word vs nm_word).
        cross_tts: Per-gate-item cross-TTS hold-out flags.

    Returns:
        Per-run metric dict (None when the run has no score npz).
    """
    npz_path = result_dir / "gate2_scores.npz"
    if not npz_path.exists():
        log(f"analyze_expB: {npz_path} missing, skip")
        return None
    blob = np.load(npz_path)
    class_ids = np.asarray([str(c) for c in blob["class_ids"]])
    labels = blob["labels"]  # present=1, absent/nearmiss=0 (pv-rest labels)
    pm_mask = np.isin(class_ids, ["present", "nearmiss"])
    nm_labels = (class_ids == "present").astype(int)

    run: dict = {
        "dir": str(result_dir),
        "n_items": int(len(class_ids)),
        "class_counts": {
            c: int((class_ids == c).sum()) for c in ("present", "absent", "nearmiss")
        },
    }
    results_path = result_dir / "gate2_results.json"
    if results_path.exists():
        meta = common.read_json(results_path).get("meta", {})
        run["meta"] = {
            "seed": meta.get("seed"),
            "train_set": meta.get("train_set"),
            "n_train_items": meta.get("n_train_items"),
            "training_flags": {
                k: v
                for k, v in (meta.get("config", {}).get("training", {}) or {}).items()
                if k in ("disc_head", "lam_disc", "lam_c", "include_negatives",
                         "residual_mode", "steps")
            },
        }
    # disc-head BCE training curve (early vs late window means): tells whether
    # the head actually converged on the task (absent negatives saturate to
    # ~0; near-miss negatives plateau high = task not learnable to convergence)
    hist_path = result_dir / "history.json"
    if hist_path.exists():
        hist = common.read_json(hist_path).get("history", {})
        l_disc = hist.get("l_disc")
        if l_disc:
            k = max(1, len(l_disc) // 10)
            run["l_disc_early_mean"] = round(float(np.mean(l_disc[:k])), 4)
            run["l_disc_late_mean"] = round(float(np.mean(l_disc[-k:])), 4)

    per_key: dict = {}
    for key in SCORE_KEYS:
        if key not in blob.files or blob[key] is None:
            continue
        arr = np.asarray(blob[key], dtype=float)
        entry: dict = {
            "present_vs_rest": _r(_safe_auc(arr, labels)),
            "present_vs_nearmiss": _r(_safe_auc(arr[pm_mask], nm_labels[pm_mask])),
        }
        # ED-stratified present-vs-nearmiss (D3 convention: strata over the
        # pv-nm subset; present items and near-miss items in the same stratum)
        ed_strata: dict = {}
        for name, lo, hi in ED_STRATA:
            m = pm_mask & (ed_arr >= lo) & (ed_arr <= hi)
            ed_strata[name] = {
                "n": int(m.sum()),
                "auc_present_vs_nearmiss": _r(_safe_auc(arr[m], nm_labels[m])),
            }
        entry["ed_strata"] = ed_strata
        # cross-TTS hold-out slice + train-voice slice
        entry["present_vs_nearmiss_cross_tts"] = _r(
            _safe_auc(arr[pm_mask & cross_tts], nm_labels[pm_mask & cross_tts])
        )
        entry["present_vs_nearmiss_train_voices"] = _r(
            _safe_auc(arr[pm_mask & ~cross_tts], nm_labels[pm_mask & ~cross_tts])
        )
        # permutation null for the pv-nearmiss AUC (D2 convention)
        entry["pv_nm_permutation_null"] = permutation_baseline(
            arr[pm_mask], nm_labels[pm_mask]
        )
        # separation (pooled sigma) on the pv-nm subset
        pos = arr[pm_mask & (class_ids == "present")]
        neg = arr[pm_mask & (class_ids == "nearmiss")]
        if len(pos) and len(neg):
            entry["separation_pooled_sigma"] = _r(score_separation(pos, neg))
            entry["mean_gap"] = _r(pos.mean() - neg.mean())
        per_key[key] = entry
    run["scores"] = per_key
    return run


def diagnose(runs: list[dict]) -> dict:
    """Apply the pre-registered diagnosis thresholds to the run table.

    The verdict keys on the DISCRIMINATIVE HEAD (disc_logit) present-vs-
    nearmiss AUC of the near-miss-trained run -- the mechanism experiment B
    tests. ``s`` (residual gap, known ~0.52-0.56 across ALL runs incl.
    absent-trained baselines) and ``s_contrast`` are reported as secondary
    evidence, not as the verdict metric.

    Args:
        runs: Per-run metric dicts (analyze_run output).

    Returns:
        Diagnosis dict (verdict + evidence + reference comparison).
    """
    # primary: disc_logit pv-nm of the near-miss-trained run(s)
    primary: dict = {"run": None, "auc": None}
    for run in runs:
        train_set = run.get("meta", {}).get("train_set") or ""
        if "nm" not in train_set or "abs" in train_set:
            continue  # only the near-miss-trained sets (not the abs baseline)
        entry = run.get("scores", {}).get("disc_logit", {})
        auc = entry.get("present_vs_nearmiss")
        if auc is not None and (primary["auc"] is None or auc > primary["auc"]):
            primary = {"run": Path(run["dir"]).name, "score_key": "disc_logit",
                       "train_set": train_set, "auc": auc}
    # secondary: best pv-nm across every run/score key (context only)
    best: dict = {"run": None, "auc": None}
    for run in runs:
        for key in ("disc_logit", "s", "s_contrast"):
            entry = run.get("scores", {}).get(key, {})
            auc = entry.get("present_vs_nearmiss")
            if auc is not None and (best["auc"] is None or auc > best["auc"]):
                best = {"run": Path(run["dir"]).name, "score_key": key, "auc": auc}
    verdict = "undetermined"
    if primary["auc"] is not None:
        if primary["auc"] >= REFERENCE["learnable_threshold_low"]:
            verdict = "data_limitation"
        elif primary["auc"] <= REFERENCE["rc1_confirmed_threshold_high"]:
            verdict = "rc1_fundamental"
        else:
            verdict = "intermediate"
    return {
        "primary_disc_logit_pv_nm": primary,
        "best_pv_nm_any_key": best,
        "verdict": verdict,
        "reference": REFERENCE,
        "note": (
            "data_limitation: disc-head pv-nm AUC >= 0.58 -> the head CAN "
            "separate near-misses when trained on real w'-inserted audio "
            "(Phase 1a failure was the missing w' training data). "
            "rc1_fundamental: disc-head pv-nm AUC <= 0.55 even with proper "
            "w' training data -> acoustic equivalence of ed-1/ed-2 pairs is "
            "fundamental for acoustic-only verification (Mode A + "
            "LM-disambiguation pivot)."
        ),
    }


def main() -> int:
    """Run the experiment-B comparison and write the analysis JSON.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir", action="append", default=None,
        help="Output dir of a trained run (gate2_scores.npz); repeatable. "
             "Default: expB_nearmiss + expB_absent_baseline + verifier_p1_improved",
    )
    parser.add_argument("--output-dir", type=str,
                        default=str(common.OUT_DIR / "expB_analysis"))
    args = parser.parse_args()

    dirs = [
        Path(d) for d in (args.result_dir or [
            str(common.OUT_DIR / "expB_nearmiss"),
            str(common.OUT_DIR / "expB_absent_baseline"),
            str(common.OUT_DIR / "verifier_p1_improved"),
        ])
    ]

    # gate meta + phoneme ED per item (CMU dict; mirrors diagnose_modeb)
    _, gate_items = scoring.load_set("gate")
    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    ed_arr = np.asarray([
        phoneme_ed(list(g2p(it["word"])), list(g2p(it["nm_word"])))
        if it.get("nm_word") and it.get("nm_word") != it.get("word") else -1
        for it in gate_items
    ])
    cross_tts = np.asarray([bool(it.get("cross_tts")) for it in gate_items])
    log(f"gate items={len(gate_items)} ed_hist={dict(zip(*np.unique(ed_arr, return_counts=True)))}")

    runs = [r for r in (analyze_run(d, gate_items, ed_arr, cross_tts) for d in dirs) if r]
    report = {"runs": runs, "diagnosis": diagnose(runs), "reference": REFERENCE}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(out_dir / "expb_analysis.json", report)
    log(f"results -> {out_dir / 'expb_analysis.json'}")

    print("\n" + "=" * 78)
    print("EXPERIMENT B — present-vs-nearmiss comparison (gate set, held out)")
    print("=" * 78)
    for run in runs:
        m = run.get("meta", {})
        print(f"\n## {Path(run['dir']).name}  train_set={m.get('train_set')} "
              f"flags={m.get('training_flags')}")
        if "l_disc_early_mean" in run:
            print(f"  l_disc early={run['l_disc_early_mean']} late={run['l_disc_late_mean']}"
                  f"  (chance=0.693; ~0 = task saturated/learnable, high plateau = not learnable)")
        for key, entry in run["scores"].items():
            pn = entry.get("pv_nm_permutation_null", {})
            print(f"  {key:12s} pv-rest={entry['present_vs_rest']}  "
                  f"pv-nm={entry['present_vs_nearmiss']}  "
                  f"sep={entry.get('separation_pooled_sigma')}  "
                  f"gap={entry.get('mean_gap')}  "
                  f"perm(null_mean={pn.get('null_mean')} p95={pn.get('null_p95')} p={pn.get('p_value')})")
            st = entry["ed_strata"]
            print(f"               ed1: n={st['ed1']['n']} "
                  f"pv-nm={st['ed1']['auc_present_vs_nearmiss']}   "
                  f"ed2: n={st['ed2']['n']} "
                  f"pv-nm={st['ed2']['auc_present_vs_nearmiss']}   "
                  f"ed3+: n={st['ed3plus']['n']} "
                  f"pv-nm={st['ed3plus']['auc_present_vs_nearmiss']}")
            print(f"               pv-nm cross-tts={entry['present_vs_nearmiss_cross_tts']} "
                  f"train-voices={entry['present_vs_nearmiss_train_voices']}")
    d = report["diagnosis"]
    print(f"\n## diagnosis: {d['verdict']}")
    print(f"## primary (disc_logit pv-nm, near-miss-trained): {d['primary_disc_logit_pv_nm']}")
    print(f"## best pv-nm any key: {d['best_pv_nm_any_key']}")
    print(f"## reference: phase1a absent-trained disc pv-nm="
          f"{REFERENCE['phase1a_absent_trained_disc_pv_nm']}  random="
          f"{REFERENCE['random_chance']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())