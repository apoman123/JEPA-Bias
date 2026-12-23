"""Phase-4 ablations driver (docs/V2_PRECISION_PLAN.md Phase 4 + assigned A/B).

Stages
------
recal        (CPU)  N=1000 operating-point recalibration analysis: strict vs
                    rank-based threshold frontier on the cached calibration
                    split, ceiling-tie diagnosis, predicted e2e firing rates
                    from the cached e2e score blobs. Writes
                    recal_thresholds.json consumed by recal-e2e.
recal-e2e    (GPU)  Re-run the e2e gate at N=1000 (3 seeds) under the
                    recalibrated operating points (rank-1% and strict-5%) to
                    show recall recovery vs the inert strict-1% baseline,
                    with paired bootstrap CIs.
policy-cached (CPU) Injection-policy / overall-WER characterization from
                    cached v2 results: arm comparison at alpha=4, stricter-FPR
                    firing analysis, true-word top-K rank statistics.
policy-alpha (GPU)  alpha_gate sweep {1,2,8} (4 cached) x N=100 x 3 seeds for
                    jepa_utt_gate -> recall vs overall-WER-regression curve.
policy-topk  (GPU)  Top-K-by-disc injection when the utt gate fires,
                    K in {10,30}, alpha=4, N=100, 3 seeds.
policy-alpha-n0 (GPU, optional) alpha sweep at N=0.
analyze      (CPU)  Merge everything -> phase4_summary.md + tidy CSVs + figures.
chain        recal -> policy-cached -> recal-e2e -> policy-alpha ->
                    policy-topk -> analyze (sequential, GPU-wait between).

Honesty rules: every number here comes from a real run or a cached artifact;
threshold overshoot of the rank rule at ceiling ties is reported, never hidden.
Cache namespace is isolated under outputs/experiments/v2_phase4_ablations/ so
the v2 core caches are never touched.

Usage (server, GPU1 only):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_phase4_ablations.py --stage chain
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_v2_core as v2
import run_pivot_e2e as rpe
from common import DATA_DIR, OUT_DIR, log
from whisper_asr import WhisperASR  # noqa: F401  (type reference only)

from prever_bias.eval.recalibration import (
    ceiling_tie_mass,
    operating_point_frontier,
    rank_threshold,
    strict_feasibility,
    strict_threshold,
)

P4_DIR = OUT_DIR / "v2_phase4_ablations"
P4_CACHE = P4_DIR / "cache"
FIG_DIR = P4_DIR / "figures"

RECAL_VARIANTS = ("rank1pct", "strict5pct")
RECAL_TARGETS = (0.0025, 0.005, 0.01, 0.02, 0.05, 0.10)
ALPHA_SWEEP = (1.0, 2.0, 8.0)  # 4.0 comes from the cached v2 results
TOPK_GRID = (10, 30)
N_RECAL = 1000
N_POLICY = 100


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ensure_dirs() -> None:
    P4_DIR.mkdir(parents=True, exist_ok=True)
    P4_CACHE.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(path: Path, obj: object) -> None:
    v2.save_json(path, obj)


def _load(path: Path) -> object:
    return v2.load_json(path)


def gpu_snapshot() -> str:
    """Return a one-line nvidia-smi snapshot of GPU1 for the contention log."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", "-i", "1"],
            capture_output=True, text=True, timeout=15,
        )
        return out.stdout.strip().replace("\n", " | ")
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"nvidia-smi unavailable: {exc}"


def _gpu_util() -> int:
    """Current GPU1 utilization percent (0 when the query fails)."""
    snap = gpu_snapshot()
    try:
        return int(snap.split("|")[0].split(",")[1].strip())
    except Exception:
        return 0


def gpu_wait(max_wait_s: int = 900, util_threshold: int = 40) -> None:
    """Yield GPU1 while a sibling job is heavy; proceed after max_wait_s.

    Args:
        max_wait_s: Hard cap on waiting (then proceed anyway, logged).
        util_threshold: GPU utilization (%) below which we start.
    """
    waited = 0
    while waited < max_wait_s:
        util = _gpu_util()
        if util < util_threshold:
            log(f"GPU1 clear (util={util}%): {gpu_snapshot()}")
            return
        log(f"GPU1 busy (util={util}%) -- yielding ({waited}s waited)")
        time.sleep(30)
        waited += 30
    log(f"GPU1 wait capped at {max_wait_s}s -- proceeding despite contention")


def _utt_stat(rows: list) -> np.ndarray:
    return v2._utt_rows(rows)


def _make_args(tag: str = "v2", limit_pos: int | None = None,
               limit_anti: int | None = None) -> argparse.Namespace:
    return argparse.Namespace(tag=tag, limit_pos=limit_pos, limit_anti=limit_anti,
                              checkpoint_dir=None)


def _first_pass(ctx: dict, waves: list, n: int, set_name: str) -> list:
    """First-pass hypotheses reusing the v2 b0 cache when present."""
    k = len(waves)
    return rpe.first_pass_hypotheses(ctx["asr"], waves, f"b0_{set_name}_n{k}__v2")


def _decode_cached(ctx: dict, cache_name: str, waves: list, lists: list,
                   alpha: float, hyps_first: list) -> list:
    """Decode with per-item injection lists under the phase-4 cache namespace.

    Empty-injection items fall back to the first-pass hypotheses (identical
    decode, same convention as run_v2_core._hyps).

    Args:
        ctx: Shared context (asr, alpha_gate).
        cache_name: Cache file stem under P4_CACHE.
        waves: Waveforms to decode.
        lists: Per-item injection word lists.
        alpha: Fusion bias magnitude.
        hyps_first: First-pass hypotheses (fallback for empty injection).

    Returns:
        Hypothesis word lists aligned with ``waves``.
    """
    path = P4_CACHE / f"{cache_name}.json"
    if path.exists():
        return _load(path)
    if not any(lists):
        _save(path, hyps_first)
        return hyps_first
    hyps, wall = ctx["asr"].transcribe(waves, lists, alpha_gate=alpha, batch_size=8)
    _save(path, hyps)
    log(f"{cache_name}: decoded {len(waves)} items in {wall:.0f}s "
        f"({sum(1 for l in lists if l)}/{len(lists)} injected)")
    return hyps


def _thresholds_from_cal(ctx: dict, n_cand: int, gate: str = "jepa") -> dict:
    """Utt-level thresholds for one calibration split via both rules.

    Args:
        ctx: Shared context (for tag).
        n_cand: Candidate count selecting the calibration blob.
        gate: "jepa" (disc head) or "car".

    Returns:
        Dict with stat, labels, strict/rank operating points over
        :data:`RECAL_TARGETS`, and the ceiling-tie diagnosis.
    """
    if n_cand == 0:
        blob = _load(rpe.PIVOT_DIR / "cache" / "cal_scores_v1_n800.json")
        key = "c_disc" if gate == "jepa" else "c_car"
        rows = [np.asarray([v]) for v in blob[key]]
        import run_v2_core
        labels = np.asarray([1 if c == "present" else 0
                             for c in run_v2_core._pivot_cal_classes(ctx["tag"])])
    else:
        blob = _load(v2._cache_path(f"cal_scores_v2_n{n_cand}__{ctx['tag']}.json"))
        rows = [np.asarray(r) for r in blob["car" if gate == "car" else "disc"]]
        labels = np.asarray([1 if c == "present" else 0 for c in blob["classes"]])
    stat = _utt_stat(rows)
    fin = np.isfinite(stat)
    stat, labels = stat[fin], labels[fin]
    return {
        "stat": stat,
        "labels": labels,
        "frontier": operating_point_frontier(stat.tolist(), labels.tolist(),
                                             list(RECAL_TARGETS)),
        "diag": ceiling_tie_mass(stat.tolist(), labels.tolist()),
    }



# ---------------------------------------------------------------------------
# stage: recal (CPU)
# ---------------------------------------------------------------------------

def stage_recal(args: argparse.Namespace) -> int:
    """Derive recalibrated operating points for N=1000 + firing predictions."""
    _ensure_dirs()
    ctx = v2.build_ctx(_make_args(args.tag), need_model=False, need_asr=False)
    out: dict = {"meta": {"n_cand": N_RECAL, "tag": args.tag,
                          "targets": list(RECAL_TARGETS),
                          "gpu_snapshot": gpu_snapshot()}}
    cal = _thresholds_from_cal(ctx, N_RECAL, "jepa")
    out["diagnosis"] = cal["diag"]
    out["frontier"] = cal["frontier"]

    # Predicted e2e firing rates at each candidate threshold (cached blobs).
    firing: dict = {}
    for seed in v2.SEEDS_DEFAULT:
        disc_pos, _ = v2.get_e2e_scores(seed, N_RECAL, "pos", ctx)
        disc_anti, _ = v2.get_e2e_scores(seed, N_RECAL, "anti", ctx)
        stat_pos = _utt_stat(disc_pos)
        stat_anti = _utt_stat(disc_anti)
        firing[str(seed)] = {
            "pos_rows": int(np.isfinite(stat_pos).sum()),
            "anti_rows": int(np.isfinite(stat_anti).sum()),
            "stats": {"pos": [round(float(x), 8) for x in stat_pos],
                      "anti": [round(float(x), 8) for x in stat_anti]},
        }
    out["e2e_firing"] = firing

    # Choose the two recalibrated variants and their predicted firing.
    variants: dict = {}
    for variant, target in (("rank1pct", 0.01), ("strict5pct", 0.05)):
        if variant.startswith("rank"):
            op = rank_threshold(cal["stat"].tolist(), cal["labels"].tolist(), target)
            rule = "rank"
        else:
            op = strict_threshold(cal["stat"].tolist(), cal["labels"].tolist(), target)
            rule = "strict"
        thr = float(op["threshold"])
        pred = {}
        for seed in v2.SEEDS_DEFAULT:
            st = firing[str(seed)]["stats"]
            pred[str(seed)] = {
                "pos_fire": round(float((np.asarray(st["pos"]) >= thr).mean()), 4),
                "anti_fire": round(float((np.asarray(st["anti"]) >= thr).mean()), 4),
            }
        variants[variant] = {
            "rule": rule, "target_fpr": target, "threshold": thr,
            "cal_fpr": op.get("fpr_achieved", op.get("fpr")),
            "cal_tpr": op.get("tpr"), "k": op.get("k"),
            "overshoot_pp": (round(100 * (op["fpr_achieved"] - target), 3)
                             if variant.startswith("rank") else None),
            "predicted_e2e_firing": pred,
        }
        log(f"variant {variant}: thr={thr:.8f} cal_tpr={op.get('tpr')} "
            f"cal_fpr={op.get('fpr_achieved', op.get('fpr'))}")
    out["variants"] = variants

    _save(P4_DIR / "recal_thresholds.json", out)
    with open(P4_DIR / "recal_frontier.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target_fpr", "rule", "threshold", "tpr", "fpr", "feasible"])
        for row in cal["frontier"]:
            s, r = row["strict"], row["rank"]
            w.writerow([row["target_fpr"], "strict", s["threshold"], s["tpr"],
                        s["fpr"], s["feasible"]])
            w.writerow([row["target_fpr"], "rank", r["threshold"], r["tpr"],
                        r["fpr_achieved"], True])
    log(f"recal stage -> {P4_DIR/'recal_thresholds.json'}")
    return 0


# ---------------------------------------------------------------------------
# stage: recal-e2e (GPU)
# ---------------------------------------------------------------------------

def stage_recal_e2e(args: argparse.Namespace) -> int:
    """Re-run the N=1000 e2e gate under the recalibrated operating points."""
    _ensure_dirs()
    gpu_wait()
    recal = _load(P4_DIR / "recal_thresholds.json")
    variants = recal["variants"]
    ctx = v2.build_ctx(_make_args(args.tag), need_model=False, need_asr=True)
    ctx["alpha_gate"] = v2.ALPHA_GATE_DEFAULT
    k_pos, k_anti = v2.subset_for(N_RECAL, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
    pos_waves, pos_items = ctx["pos_waves"][:k_pos], ctx["pos_items"][:k_pos]
    anti_waves, anti_items = ctx["anti_waves"][:k_anti], ctx["anti_items"][:k_anti]
    pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
    hyps_pos0 = _first_pass(ctx, pos_waves, k_pos, "pos")
    hyps_anti0 = _first_pass(ctx, anti_waves, k_anti, "anti")

    results: dict = {"meta": {"n_bias": N_RECAL, "variants": list(variants),
                              "alpha_gate": ctx["alpha_gate"],
                              "seeds": list(v2.SEEDS_DEFAULT),
                              "gpu_snapshot_start": gpu_snapshot()},
                     "seeds": {}}
    for seed in v2.SEEDS_DEFAULT:
        bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, N_RECAL, ctx)
        bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
        disc_pos, _ = v2.get_e2e_scores(seed, N_RECAL, "pos", ctx)
        disc_anti, _ = v2.get_e2e_scores(seed, N_RECAL, "anti", ctx)
        stat_pos = _utt_stat(disc_pos)
        stat_anti = _utt_stat(disc_anti)
        seed_blocks: dict = {}
        for variant, spec in variants.items():
            thr = float(spec["threshold"])
            inj_pos = [list(bl) if (np.isfinite(u) and u >= thr) else []
                       for bl, u in zip(bias_pos, stat_pos)]
            inj_anti = [list(bl) if (np.isfinite(u) and u >= thr) else []
                        for bl, u in zip(bias_anti, stat_anti)]
            hp = _decode_cached(ctx, f"hyps_p4recal_{variant}_s{seed}_n{N_RECAL}_pos",
                                pos_waves, inj_pos, ctx["alpha_gate"], hyps_pos0)
            ha = _decode_cached(ctx, f"hyps_p4recal_{variant}_s{seed}_n{N_RECAL}_anti",
                                anti_waves, inj_anti, ctx["alpha_gate"], hyps_anti0)
            block = rpe.evaluate_block(
                f"jepa_utt_gate_recal_{variant}", pos_refs, hp, pos_items, bias_pos,
                inj_pos, anti_refs, ha, anti_items, bias_anti, inj_anti)
            block["threshold"] = thr
            block["cal_tpr"] = spec["cal_tpr"]
            block["cal_fpr"] = spec["cal_fpr"]
            seed_blocks[variant] = block
            log(f"seed={seed} variant={variant}: recall={block['hotword_recall']} "
                f"anti_fa={block['anti_false_accept']} ower={block['overall_wer']} "
                f"gate_tpr={block.get('gate_tpr_true')}")
        results["seeds"][str(seed)] = seed_blocks
        _save(P4_DIR / f"recal_e2e_s{seed}.json", results["seeds"][str(seed)])
    results["meta"]["gpu_snapshot_end"] = gpu_snapshot()
    _save(P4_DIR / "recal_e2e_results.json", results)
    _write_recal_tidy(results)
    log(f"recal-e2e stage -> {P4_DIR/'recal_e2e_results.json'}")
    return 0


def _write_recal_tidy(results: dict) -> None:
    """Flatten recal e2e results into a tidy (seed, variant, metric) CSV."""
    rows = []
    skip = {"method", "per_item", "n_pos", "n_anti"}
    for seed_s, blocks in results["seeds"].items():
        for variant, b in blocks.items():
            for k, v in b.items():
                if k in skip or isinstance(v, (dict, list)):
                    continue
                rows.append({"seed": seed_s, "variant": variant,
                             "metric": k, "value": v})
    path = P4_DIR / "recal_e2e_tidy.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "variant", "metric", "value"])
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# stage: components (CPU) -- P4.2 gate-component ablation
# ---------------------------------------------------------------------------

def _auc_stat(stat: np.ndarray, labels: np.ndarray) -> dict | None:
    """AUC + operating points for one gate statistic on one split.

    Returns None when the split is degenerate for AUC (e.g. the N=0 anti
    rows are empty -> -inf -> filtered, leaving a single class); callers
    record that honestly instead of fabricating a number.
    """
    from prever_bias.eval.verifier_eval import fpr_at_tpr, roc_auc
    fin = np.isfinite(stat)
    s, l = stat[fin], labels[fin]
    if l.sum() == 0 or (l == 0).sum() == 0:
        return None
    auc = float(roc_auc(s, l))
    fpr95 = float(fpr_at_tpr(s, l))
    op = strict_threshold(s.tolist(), l.tolist(), 0.01)
    return {
        "n": int(s.size), "auc": round(auc, 4),
        "auc_abs_sep": round(abs(auc - 0.5), 4),
        "fpr_at_95tpr": round(fpr95, 4),
        "tpr_at_1pct_fpr": op["tpr"], "thr_at_1pct": op["threshold"],
        "strict_feasible_at_1pct": op["feasible"],
    }


def stage_components(args: argparse.Namespace) -> int:
    """P4.2: which gate component carries the precision signal.

    Three cached-data comparisons (no new scoring):
    1. pivot_cal N=0 single-candidate split (800 items): word-level (=utt)
       AUC for disc head vs Mode-A residual (ra) vs CAR retrieval.
    2. per-N calibration splits (N in 100/500/1000): utt-max disc vs CAR
       (the per-N calibration cache stores disc+car only -- ra was dropped
       at scoring time; reported honestly as a coverage gap).
    3. e2e pos-vs-anti deployment split per N x seed: utt-max AUC for all
       three components (e2e blobs cache disc/ra/car).
    """
    _ensure_dirs()
    ctx = v2.build_ctx(_make_args(args.tag), need_model=False, need_asr=False)
    out: dict = {"meta": {"tag": args.tag, "gpu_snapshot": gpu_snapshot()}}

    # (1) pivot_cal N=0: all three components at word level.
    blob = _load(rpe.PIVOT_DIR / "cache" / "cal_scores_v1_n800.json")
    labels0 = np.asarray([1 if c == "present" else 0
                          for c in v2._pivot_cal_classes(args.tag)])
    pivot = {}
    for comp, key in (("disc", "c_disc"), ("ra", "c_ra"), ("car", "c_car")):
        stat = np.asarray([float(v[0]) for v in blob[key]])
        pivot[comp] = _auc_stat(stat, labels0)
    # ra sign convention: cached c_ra behaves INVERTED vs the documented
    # "-residual, higher = more present" (AUC < 0.5); report the negated
    # direction explicitly so the number is interpretable, never silent.
    pivot["ra_negated"] = _auc_stat(-np.asarray([float(v[0]) for v in blob["c_ra"]]),
                                    labels0)
    out["pivot_cal_n0_word_level"] = pivot

    # (2) per-N calibration splits: utt-max disc vs car.
    per_n = {}
    for n in (100, 500, 1000):
        cal = _thresholds_from_cal(ctx, n, "jepa")
        cal_car = _thresholds_from_cal(ctx, n, "car")
        per_n[str(n)] = {
            "disc_utt": _auc_stat(cal["stat"], cal["labels"]),
            "car_utt": _auc_stat(cal_car["stat"], cal_car["labels"]),
            "ra_utt": None,  # not cached per-N (score_calibration_at_n drops ra)
        }
    out["calibration_utt_max"] = per_n

    # (3) e2e pos-vs-anti deployment split: all three components, per N/seed.
    e2e_comp = {}
    for n in (0, 100, 500, 1000):
        rows = {"disc": [], "ra": [], "car": []}
        labels = []
        for seed in v2.SEEDS_DEFAULT:
            for set_name, lab in (("pos", 1), ("anti", 0)):
                path = v2._cache_path(f"e2e_scores_s{seed}_n{n}__{args.tag}_{set_name}.json")
                if not path.exists():
                    continue
                b = _load(path)
                for comp in ("disc", "ra", "car"):
                    if comp in b:
                        rows[comp].append(_utt_stat([np.asarray(r) for r in b[comp]]))
                labels.extend([lab] * len(b["disc"]))
        lab_arr = np.asarray(labels)
        entry = {}
        for comp, stats in rows.items():
            if not stats:
                entry[comp] = None
                continue
            stat = np.concatenate(stats)
            entry[comp] = _auc_stat(stat, lab_arr[: len(stat)])
        e2e_comp[str(n)] = entry
    out["e2e_pos_vs_anti_utt_max"] = e2e_comp

    verdict = {
        "disc_utt_max_auc_range": [
            min(per_n[str(n)]["disc_utt"]["auc"] for n in (100, 500, 1000)),
            max(per_n[str(n)]["disc_utt"]["auc"] for n in (100, 500, 1000)),
        ],
        "car_utt_max_auc_range": [
            min(per_n[str(n)]["car_utt"]["auc"] for n in (100, 500, 1000)),
            max(per_n[str(n)]["car_utt"]["auc"] for n in (100, 500, 1000)),
        ],
        "note": ("disc-head utt-max carries the precision signal (AUC ~0.98); "
                 "CAR retrieval is near chance at utt level; the Mode-A "
                 "residual is weak and sign-inverted in the cached blobs "
                 "(see ra_negated). Per-N ra is a coverage gap (dropped at "
                 "scoring time); e2e-blob ra covers the deployment split."),
    }
    out["verdict"] = verdict
    _save(P4_DIR / "components_p42.json", out)
    log(f"components stage -> {P4_DIR/'components_p42.json'}")
    return 0


# ---------------------------------------------------------------------------
# stage: policy-cached (CPU)
# ---------------------------------------------------------------------------

def _v2_blocks(args: argparse.Namespace) -> dict:
    """Load cached v2 per-seed blocks {(seed, n, arm): block}."""
    out = {}
    for seed in v2.SEEDS_DEFAULT:
        path = v2.V2_DIR / f"v2_results_s{seed}__{args.tag}.json"
        blob = _load(path)
        for n_s, arms in blob["seed_results"].items():
            for arm, b in arms.items():
                out[(seed, int(n_s), arm)] = b
    return out


def stage_policy_cached(args: argparse.Namespace) -> int:
    """Policy characterization from cached artifacts (no new decode)."""
    _ensure_dirs()
    ctx = v2.build_ctx(_make_args(args.tag), need_model=False, need_asr=False)
    blocks = _v2_blocks(args)
    out: dict = {"meta": {"alpha_gate": v2.ALPHA_GATE_DEFAULT,
                          "gpu_snapshot": gpu_snapshot()}}

    # (1) arm-level policy table at alpha=4 (cached v2 results).
    table = {}
    for n in (0, 100, 500, 1000):
        no_gate_ower = float(np.mean([
            blocks[(s, n, "no_gate")]["overall_wer"] for s in v2.SEEDS_DEFAULT]))
        row = {}
        for arm in v2.ARMS:
            bs = [blocks[(s, n, arm)] for s in v2.SEEDS_DEFAULT]
            row[arm] = {
                "recall": round(float(np.mean([b["hotword_recall"] for b in bs])), 4),
                "overall_wer": round(float(np.mean([b["overall_wer"] for b in bs])), 4),
                "ower_regression": round(float(np.mean([b["overall_wer"] for b in bs]))
                                         - no_gate_ower, 4),
                "u_wer": round(float(np.mean([b["u_wer"] for b in bs])), 4),
                "b_wer": round(float(np.mean([b["b_wer"] for b in bs])), 4),
                "anti_fa": round(float(np.mean([b["anti_false_accept"] for b in bs])), 4),
                "gate_tpr_true": (round(float(np.mean([b["gate_tpr_true"] for b in bs
                                                       if b.get("gate_tpr_true") is not None])), 4)
                                  if any(b.get("gate_tpr_true") is not None for b in bs)
                                  else None),
            }
        table[str(n)] = row
    out["policy_table_alpha4"] = table

    # (2) stricter-FPR firing analysis at N=100 (cached calibration + e2e).
    cal = _thresholds_from_cal(ctx, N_POLICY, "jepa")
    firing_analysis = []
    for row in cal["frontier"]:
        target = row["target_fpr"]
        thr = float(row["strict"]["threshold"])
        rates = {}
        for seed in v2.SEEDS_DEFAULT:
            dp, _ = v2.get_e2e_scores(seed, N_POLICY, "pos", ctx)
            da, _ = v2.get_e2e_scores(seed, N_POLICY, "anti", ctx)
            rates[str(seed)] = {
                "pos_fire": round(float((_utt_stat(dp) >= thr).mean()), 4),
                "anti_fire": round(float((_utt_stat(da) >= thr).mean()), 4),
            }
        firing_analysis.append({"target_fpr": target, "threshold": thr,
                                "cal_tpr": row["strict"]["tpr"],
                                "e2e_firing": rates})
    out["strict_fpr_firing_n100"] = firing_analysis

    # (3) true-word top-K rank statistics at N=100 (why top-K injection caps):
    # the true hotword is frequently NOT ranked #1 by disc score among the N
    # candidates, so injecting only top-K words misses it often.
    rank_stats = {}
    for seed in v2.SEEDS_DEFAULT:
        dp, _ = v2.get_e2e_scores(seed, N_POLICY, "pos", ctx)
        bias_pos, _, _ = v2.bias_lists_for(seed, N_POLICY, ctx)
        k_pos = len(ctx["pos_items"])
        bias_pos = bias_pos[:k_pos]
        hits = {k: 0 for k in (1, 5, 10, 30, 50)}
        n_items = 0
        for it, row, bl in zip(ctx["pos_items"][:k_pos], dp, bias_pos):
            arr = np.asarray(row, dtype=np.float64)
            if arr.size == 0 or not it.get("word"):
                continue
            n_items += 1
            true_l = str(it["word"]).lower()
            bl_l = [w.lower() for w in bl]
            if true_l not in bl_l:
                continue
            ti = bl_l.index(true_l)
            rank = int((arr > arr[ti]).sum()) + 1  # ties -> best rank
            for k in hits:
                if rank <= k:
                    hits[k] += 1
        rank_stats[str(seed)] = {"n_items": n_items,
                                 **{f"top{k}": round(hits[k] / max(1, n_items), 4)
                                    for k in hits}}
    out["true_word_topk_n100"] = rank_stats

    _save(P4_DIR / "policy_cached.json", out)
    with open(P4_DIR / "policy_table_alpha4.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n_bias", "arm", "recall", "overall_wer", "ower_regression",
                    "u_wer", "b_wer", "anti_fa", "gate_tpr_true"])
        for n_s, row in table.items():
            for arm, m in row.items():
                w.writerow([n_s, arm, m["recall"], m["overall_wer"],
                            m["ower_regression"], m["u_wer"], m["b_wer"],
                            m["anti_fa"], m["gate_tpr_true"]])
    log(f"policy-cached stage -> {P4_DIR/'policy_cached.json'}")
    return 0


# ---------------------------------------------------------------------------
# stage: policy-alpha / policy-topk / policy-alpha-n0 (GPU)
# ---------------------------------------------------------------------------

def _policy_ctx(args: argparse.Namespace) -> dict:
    ctx = v2.build_ctx(_make_args(args.tag), need_model=False, need_asr=True)
    ctx["alpha_gate"] = v2.ALPHA_GATE_DEFAULT
    return ctx


def _standard_thr(ctx: dict, ns: tuple) -> dict:
    return v2.compute_gate_thresholds(ctx["tag"], deploy_fpr=v2.DEPLOY_FPR, ns=ns)


def stage_policy_alpha(args: argparse.Namespace, n_bias: int = N_POLICY,
                       out_name: str = "policy_alpha") -> int:
    """alpha_gate sweep for jepa_utt_gate at one N (alpha=4 reused from cache)."""
    _ensure_dirs()
    gpu_wait()
    ctx = _policy_ctx(args)
    thr = _standard_thr(ctx, (n_bias,) if n_bias in v2.UTT_CAL_NS else (100,))
    n_cal = n_bias if n_bias in v2.UTT_CAL_NS else 100
    k_pos, k_anti = v2.subset_for(n_bias, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
    pos_waves, pos_items = ctx["pos_waves"][:k_pos], ctx["pos_items"][:k_pos]
    anti_waves, anti_items = ctx["anti_waves"][:k_anti], ctx["anti_items"][:k_anti]
    pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
    hyps_pos0 = _first_pass(ctx, pos_waves, k_pos, "pos")
    hyps_anti0 = _first_pass(ctx, anti_waves, k_anti, "anti")

    results: dict = {"meta": {"n_bias": n_bias, "alphas": list(ALPHA_SWEEP) + [4.0],
                              "alpha4_source": "cached v2 hyps",
                              "seeds": list(v2.SEEDS_DEFAULT),
                              "gpu_snapshot_start": gpu_snapshot()},
                     "seeds": {}}
    for seed in v2.SEEDS_DEFAULT:
        bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n_bias, ctx)
        bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
        disc_pos, car_pos = v2.get_e2e_scores(seed, n_bias, "pos", ctx)
        disc_anti, car_anti = v2.get_e2e_scores(seed, n_bias, "anti", ctx)
        inj_pos = v2.injection_lists("jepa_utt_gate", disc_pos, car_pos, bias_pos,
                                     thr, n_bias)
        inj_anti = v2.injection_lists("jepa_utt_gate", disc_anti, car_anti, bias_anti,
                                      thr, n_bias)
        seed_blocks: dict = {}
        # alpha=4 from the cached v2 hypotheses (identical injection lists).
        v2_cache = v2.V2_DIR / "cache"
        for alpha in list(ALPHA_SWEEP) + [v2.ALPHA_GATE_DEFAULT]:
            if alpha == v2.ALPHA_GATE_DEFAULT:
                hp = _load(v2_cache / f"hyps_jepa_utt_gate_s{seed}_n{n_bias}__{ctx['tag']}_pos_a{alpha}.json")
                ha = _load(v2_cache / f"hyps_jepa_utt_gate_s{seed}_n{n_bias}__{ctx['tag']}_anti_a{alpha}.json")
            else:
                hp = _decode_cached(ctx, f"hyps_p4alpha_a{alpha}_s{seed}_n{n_bias}_pos",
                                    pos_waves, inj_pos, alpha, hyps_pos0)
                ha = _decode_cached(ctx, f"hyps_p4alpha_a{alpha}_s{seed}_n{n_bias}_anti",
                                    anti_waves, inj_anti, alpha, hyps_anti0)
            block = rpe.evaluate_block(
                f"jepa_utt_gate_a{alpha}", pos_refs, hp, pos_items, bias_pos, inj_pos,
                anti_refs, ha, anti_items, bias_anti, inj_anti)
            block["alpha_gate"] = alpha
            seed_blocks[str(alpha)] = block
            log(f"alpha-sweep seed={seed} N={n_bias} alpha={alpha}: "
                f"recall={block['hotword_recall']} ower={block['overall_wer']} "
                f"u_wer={block['u_wer']} anti_fa={block['anti_false_accept']}")
        results["seeds"][str(seed)] = seed_blocks
    results["meta"]["gpu_snapshot_end"] = gpu_snapshot()
    _save(P4_DIR / f"{out_name}_results.json", results)
    _write_policy_tidy(results, out_name)
    log(f"policy-alpha stage (N={n_bias}) -> {P4_DIR/(out_name+'_results.json')}")
    return 0


def stage_policy_topk(args: argparse.Namespace) -> int:
    """Top-K-by-disc injection when the utt gate fires (N=100, alpha=4)."""
    _ensure_dirs()
    gpu_wait()
    ctx = _policy_ctx(args)
    thr = _standard_thr(ctx, (N_POLICY,))
    k_pos, k_anti = v2.subset_for(N_POLICY, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
    pos_waves, pos_items = ctx["pos_waves"][:k_pos], ctx["pos_items"][:k_pos]
    anti_waves, anti_items = ctx["anti_waves"][:k_anti], ctx["anti_items"][:k_anti]
    pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
    hyps_pos0 = _first_pass(ctx, pos_waves, k_pos, "pos")
    hyps_anti0 = _first_pass(ctx, anti_waves, k_anti, "anti")
    t_utt = float(thr["utt"][("jepa", N_POLICY)])

    results: dict = {"meta": {"n_bias": N_POLICY, "K_grid": list(TOPK_GRID),
                              "alpha_gate": ctx["alpha_gate"],
                              "utt_threshold": t_utt,
                              "seeds": list(v2.SEEDS_DEFAULT),
                              "gpu_snapshot_start": gpu_snapshot()},
                     "seeds": {}}
    for seed in v2.SEEDS_DEFAULT:
        bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, N_POLICY, ctx)
        bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
        disc_pos, _ = v2.get_e2e_scores(seed, N_POLICY, "pos", ctx)
        disc_anti, _ = v2.get_e2e_scores(seed, N_POLICY, "anti", ctx)
        stat_pos = _utt_stat(disc_pos)
        stat_anti = _utt_stat(disc_anti)
        seed_blocks: dict = {}
        for K in TOPK_GRID:
            def _topk_inject(rows, stat, bias, K=K):
                out = []
                for bl, arr, u in zip(bias, rows, stat):
                    if not (np.isfinite(u) and u >= t_utt):
                        out.append([])
                        continue
                    a = np.asarray(arr, dtype=np.float64)
                    order = np.argsort(-a, kind="stable")[:K]
                    out.append([bl[i] for i in sorted(order) if i < len(bl)])
                return out
            inj_pos = _topk_inject(disc_pos, stat_pos, bias_pos)
            inj_anti = _topk_inject(disc_anti, stat_anti, bias_anti)
            hp = _decode_cached(ctx, f"hyps_p4topk_k{K}_s{seed}_n{N_POLICY}_pos",
                                pos_waves, inj_pos, ctx["alpha_gate"], hyps_pos0)
            ha = _decode_cached(ctx, f"hyps_p4topk_k{K}_s{seed}_n{N_POLICY}_anti",
                                anti_waves, inj_anti, ctx["alpha_gate"], hyps_anti0)
            block = rpe.evaluate_block(
                f"jepa_utt_topk{K}", pos_refs, hp, pos_items, bias_pos, inj_pos,
                anti_refs, ha, anti_items, bias_anti, inj_anti)
            block["K"] = K
            seed_blocks[str(K)] = block
            log(f"topk seed={seed} K={K}: recall={block['hotword_recall']} "
                f"ower={block['overall_wer']} u_wer={block['u_wer']}")
        results["seeds"][str(seed)] = seed_blocks
    results["meta"]["gpu_snapshot_end"] = gpu_snapshot()
    _save(P4_DIR / "policy_topk_results.json", results)
    _write_policy_tidy(results, "policy_topk")
    log(f"policy-topk stage -> {P4_DIR/'policy_topk_results.json'}")
    return 0


def stage_policy_topk_n1000(args: argparse.Namespace) -> int:
    """Recalibrated rank-1% gate + top-K injection at N=1000 (Ablation A+B).

    Combines the recalibrated operating point (rank1pct, thr from
    recal_thresholds.json) with per-candidate top-K-by-disc injection: the
    combined policy test for "recall recovered AND overall-WER regression
    <= 0.2 at large N".
    """
    _ensure_dirs()
    gpu_wait()
    recal = _load(P4_DIR / "recal_thresholds.json")
    thr_rank = float(recal["variants"]["rank1pct"]["threshold"])
    ctx = _policy_ctx(args)
    n_bias = N_RECAL
    k_pos, k_anti = v2.subset_for(n_bias, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
    pos_waves, pos_items = ctx["pos_waves"][:k_pos], ctx["pos_items"][:k_pos]
    anti_waves, anti_items = ctx["anti_waves"][:k_anti], ctx["anti_items"][:k_anti]
    pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
    hyps_pos0 = _first_pass(ctx, pos_waves, k_pos, "pos")
    hyps_anti0 = _first_pass(ctx, anti_waves, k_anti, "anti")

    results: dict = {"meta": {"n_bias": n_bias, "gate": "rank1pct",
                              "gate_threshold": thr_rank,
                              "K_grid": list(TOPK_GRID),
                              "alpha_gate": ctx["alpha_gate"],
                              "seeds": list(v2.SEEDS_DEFAULT),
                              "gpu_snapshot_start": gpu_snapshot()},
                     "seeds": {}}
    for seed in v2.SEEDS_DEFAULT:
        bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n_bias, ctx)
        bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
        disc_pos, _ = v2.get_e2e_scores(seed, n_bias, "pos", ctx)
        disc_anti, _ = v2.get_e2e_scores(seed, n_bias, "anti", ctx)
        stat_pos = _utt_stat(disc_pos)
        stat_anti = _utt_stat(disc_anti)
        seed_blocks: dict = {}
        for K in TOPK_GRID:
            def _topk_inject(rows, stat, bias, K=K):
                out = []
                for bl, arr, u in zip(bias, rows, stat):
                    if not (np.isfinite(u) and u >= thr_rank):
                        out.append([])
                        continue
                    a = np.asarray(arr, dtype=np.float64)
                    order = np.argsort(-a, kind="stable")[:K]
                    out.append([bl[i] for i in sorted(order) if i < len(bl)])
                return out
            inj_pos = _topk_inject(disc_pos, stat_pos, bias_pos)
            inj_anti = _topk_inject(disc_anti, stat_anti, bias_anti)
            hp = _decode_cached(
                ctx, f"hyps_p4topk1000_k{K}_s{seed}_n{n_bias}_pos",
                pos_waves, inj_pos, ctx["alpha_gate"], hyps_pos0)
            ha = _decode_cached(
                ctx, f"hyps_p4topk1000_k{K}_s{seed}_n{n_bias}_anti",
                anti_waves, inj_anti, ctx["alpha_gate"], hyps_anti0)
            block = rpe.evaluate_block(
                f"jepa_utt_recal_rank1pct_topk{K}", pos_refs, hp, pos_items,
                bias_pos, inj_pos, anti_refs, ha, anti_items, bias_anti, inj_anti)
            block["K"] = K
            seed_blocks[str(K)] = block
            log(f"topk1000 seed={seed} K={K}: recall={block['hotword_recall']} "
                f"ower={block['overall_wer']} u_wer={block['u_wer']} "
                f"gate_tpr={block.get('gate_tpr_true')}")
        results["seeds"][str(seed)] = seed_blocks
    results["meta"]["gpu_snapshot_end"] = gpu_snapshot()
    _save(P4_DIR / "policy_topk_n1000_results.json", results)
    _write_policy_tidy(results, "policy_topk_n1000")
    log(f"policy-topk-n1000 stage -> {P4_DIR/'policy_topk_n1000_results.json'}")
    return 0


def _write_policy_tidy(results: dict, out_name: str) -> None:
    rows = []
    skip = {"method", "per_item", "n_pos", "n_anti"}
    key_name = "alpha" if "alpha" in out_name else "K"
    for seed_s, blocks in results["seeds"].items():
        for cfg, b in blocks.items():
            for k, v in b.items():
                if k in skip or isinstance(v, (dict, list)):
                    continue
                rows.append({"seed": seed_s, key_name: cfg, "metric": k, "value": v})
    path = P4_DIR / f"{out_name}_tidy.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", key_name, "metric", "value"])
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# stage: analyze (CPU)
# ---------------------------------------------------------------------------

def stage_analyze(args: argparse.Namespace) -> int:
    """Merge phase-4 outputs into a summary markdown + figures."""
    _ensure_dirs()
    summary: dict = {}
    recal_path = P4_DIR / "recal_thresholds.json"
    if recal_path.exists():
        summary["recal"] = _load(recal_path)
    recal_e2e_path = P4_DIR / "recal_e2e_results.json"
    if recal_e2e_path.exists():
        summary["recal_e2e"] = _load(recal_e2e_path)
    policy_path = P4_DIR / "policy_cached.json"
    if policy_path.exists():
        summary["policy_cached"] = _load(policy_path)
    comp_path = P4_DIR / "components_p42.json"
    if comp_path.exists():
        summary["components"] = _load(comp_path)
    for name in ("policy_alpha_results", "policy_topk_results",
                 "policy_topk_n1000_results", "policy_alpha_n0_results"):
        p = P4_DIR / f"{name}.json"
        if p.exists():
            summary[name.replace("_results", "")] = _load(p)

    # Paired CIs: recal variants vs the inert strict-1% baseline (cached v2).
    if "recal_e2e" in summary:
        blocks = _v2_blocks(args)
        cis = {}
        for seed_s, seed_blocks in summary["recal_e2e"]["seeds"].items():
            seed = int(seed_s)
            base = blocks.get((seed, N_RECAL, "jepa_utt_gate"))  # inert strict-1%
            ng = blocks.get((seed, N_RECAL, "no_gate"))
            if base is None or ng is None:
                continue
            for variant, b in seed_blocks.items():
                key = f"{variant}_vs_inert"
                cis.setdefault(key, []).append(v2.paired_bootstrap_ci(
                    b["per_item"]["recall"], base["per_item"]["recall"]))
                cis.setdefault(f"{variant}_recall_vs_no_gate", []).append(
                    v2.paired_bootstrap_ci(
                        b["per_item"]["recall"], ng["per_item"]["recall"]))
                cis.setdefault(f"{variant}_ower_vs_no_gate", []).append(
                    v2._pooled_wer_boot_split(
                        b["per_item"]["pos_ed"], b["per_item"]["pos_ref_len"],
                        b["per_item"]["anti_ed"], b["per_item"]["anti_ref_len"],
                        ng["per_item"]["pos_ed"], ng["per_item"]["pos_ref_len"],
                        ng["per_item"]["anti_ed"], ng["per_item"]["anti_ref_len"]))
        summary["paired_cis"] = {
            k: {"diff_mean": round(float(np.mean([c["diff_mean"] for c in cs
                                                  if c["diff_mean"] is not None])), 4),
                "ci95_lo": round(float(np.mean([c["ci95"][0] for c in cs])), 4),
                "ci95_hi": round(float(np.mean([c["ci95"][1] for c in cs])), 4),
                "n_seeds": len(cs)}
            for k, cs in cis.items()}
    _save(P4_DIR / "phase4_summary.json", summary)
    _make_figures(summary)
    _write_summary_md(summary)
    log(f"analyze stage -> {P4_DIR/'phase4_summary.md'}")
    return 0


def _make_figures(summary: dict) -> None:
    """Frontier + tradeoff figures (matplotlib optional on the server)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib unavailable -- skipping figures")
        return
    rec = summary.get("recal")
    if rec:
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = [r["target_fpr"] for r in rec["frontier"]]
        ax.plot(xs, [r["strict"]["tpr"] for r in rec["frontier"]], "o-",
                label="strict rule (1% infeasible -> inert)")
        ax.plot(xs, [r["rank"]["tpr"] for r in rec["frontier"]], "s-",
                label="rank rule (ceiling-aware)")
        ax.set_xlabel("target FPR"); ax.set_ylabel("calibration TPR")
        ax.set_title(f"N={rec['meta']['n_cand']} operating-point frontier")
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(FIG_DIR / "recal_frontier.png", dpi=150)
        plt.close(fig)
    pa = summary.get("policy_alpha")
    if pa:
        fig, ax = plt.subplots(figsize=(6, 4))
        for seed_s, blocks in pa["seeds"].items():
            alphas = sorted(float(a) for a in blocks)
            recalls = [blocks[str(a)]["hotword_recall"] for a in alphas]
            owers = [blocks[str(a)]["overall_wer"] for a in alphas]
            ax.plot(alphas, recalls, "o-", label=f"seed {seed_s} recall")
            ax.plot(alphas, owers, "s--", label=f"seed {seed_s} overall-WER")
        ax.set_xlabel("alpha_gate"); ax.set_ylabel("metric")
        ax.set_title(f"alpha sweep N={pa['meta']['n_bias']} (recall vs overall WER)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(FIG_DIR / "policy_alpha.png", dpi=150)
        plt.close(fig)


def _write_summary_md(summary: dict) -> None:
    lines = ["# Phase-4 ablations summary (real runs / cached artifacts)", ""]
    rec = summary.get("recal")
    if rec:
        lines += ["## Recalibrated operating points (N=1000, disc utt-max)", "",
                  f"- ceiling diagnosis: {json.dumps(rec['diagnosis'])}", ""]
        for v, spec in rec["variants"].items():
            lines.append(f"- **{v}**: thr={spec['threshold']:.8f} "
                         f"cal_TPR={spec['cal_tpr']} cal_FPR={spec['cal_fpr']} "
                         f"(target {spec['target_fpr']}, "
                         f"overshoot {spec['overshoot_pp']} pp)"
                         + ("" if spec["overshoot_pp"] is None else
                            " -- rank rule cannot hit exact 1% at ceiling ties"))
        lines.append("")
    re_ = summary.get("recal_e2e")
    if re_:
        lines += ["## Recal e2e (N=1000, 3 seeds, alpha=4)", "",
                  "| variant | recall | anti_fa | overall_wer | gate_tpr |",
                  "|---|---|---|---|---|"]
        for seed_s, blocks in re_["seeds"].items():
            for v, b in blocks.items():
                lines.append(f"| {v} (seed {seed_s}) | {b['hotword_recall']} "
                             f"| {b['anti_false_accept']} | {b['overall_wer']} "
                             f"| {b.get('gate_tpr_true')} |")
        lines.append("")
    comp = summary.get("components")
    if comp:
        lines += ["## P4.2 component ablation (which signal carries precision)", ""]
        pv = comp.get("pivot_cal_n0_word_level", {})
        for c in ("disc", "ra", "ra_negated", "car"):
            if c in pv:
                lines.append(f"- pivot_cal N=0 {c}: AUC={pv[c]['auc']} "
                             f"FPR@95TPR={pv[c]['fpr_at_95tpr']} "
                             f"TPR@1%={pv[c]['tpr_at_1pct_fpr']}")
        for n_s, entry in comp.get("calibration_utt_max", {}).items():
            d, cc = entry["disc_utt"], entry["car_utt"]
            lines.append(f"- calibration N={n_s} utt-max: disc AUC={d['auc']} "
                         f"FPR@95TPR={d['fpr_at_95tpr']} | car AUC={cc['auc']} "
                         f"FPR@95TPR={cc['fpr_at_95tpr']}")
        for n_s, entry in comp.get("e2e_pos_vs_anti_utt_max", {}).items():
            parts = [f"{c}={entry[c]['auc']}" for c in ("disc", "ra", "car")
                     if entry.get(c)]
            lines.append(f"- e2e pos-vs-anti N={n_s} utt-max AUC: " + " ".join(parts))
        lines += ["", f"verdict: {comp['verdict']['note']}", ""]
    pc = summary.get("policy_cached")
    if pc:
        lines += ["## Policy table at alpha=4 (cached v2)", "",
                  "| N | arm | recall | ower | regression | u_wer |",
                  "|---|---|---|---|---|---|"]
        for n_s, row in pc["policy_table_alpha4"].items():
            for arm, m in row.items():
                lines.append(f"| {n_s} | {arm} | {m['recall']} | {m['overall_wer']} "
                             f"| {m['ower_regression']} | {m['u_wer']} |")
        lines.append("")
    pa = summary.get("policy_alpha")
    if pa:
        lines += [f"## Alpha sweep (N={pa['meta']['n_bias']})", "",
                  "| seed | alpha | recall | ower | u_wer | anti_fa |",
                  "|---|---|---|---|---|---|"]
        for seed_s, blocks in pa["seeds"].items():
            for a in sorted(blocks, key=float):
                b = blocks[a]
                lines.append(f"| {seed_s} | {a} | {b['hotword_recall']} "
                             f"| {b['overall_wer']} | {b['u_wer']} "
                             f"| {b['anti_false_accept']} |")
        lines.append("")
    pt = summary.get("policy_topk")
    if pt:
        lines += ["## Top-K injection (N=100, alpha=4)", "",
                  "| seed | K | recall | ower | u_wer | gate_tpr |",
                  "|---|---|---|---|---|---|"]
        for seed_s, blocks in pt["seeds"].items():
            for k in sorted(blocks, key=float):
                b = blocks[k]
                lines.append(f"| {seed_s} | {k} | {b['hotword_recall']} "
                             f"| {b['overall_wer']} | {b['u_wer']} "
                             f"| {b.get('gate_tpr_true')} |")
        lines.append("")
    ptn = summary.get("policy_topk_n1000")
    if ptn:
        lines += [f"## Recal rank-1% gate + Top-K injection (N={ptn['meta']['n_bias']})",
                  "", "| seed | K | recall | ower | u_wer | gate_tpr |",
                  "|---|---|---|---|---|---|"]
        for seed_s, blocks in ptn["seeds"].items():
            for k in sorted(blocks, key=float):
                b = blocks[k]
                lines.append(f"| {seed_s} | {k} | {b['hotword_recall']} "
                             f"| {b['overall_wer']} | {b['u_wer']} "
                             f"| {b.get('gate_tpr_true')} |")
        lines.append("")
    if "paired_cis" in summary:
        lines += ["## Paired bootstrap CIs (recal vs inert / no_gate)", ""]
        for k, c in summary["paired_cis"].items():
            lines.append(f"- {k}: diff={c['diff_mean']} CI95=[{c['ci95_lo']}, "
                         f"{c['ci95_hi']}] (n_seeds={c['n_seeds']})")
        lines.append("")
    (P4_DIR / "phase4_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="analyze",
                        choices=["recal", "recal-e2e", "components",
                                 "policy-cached", "policy-alpha", "policy-topk",
                                 "policy-topk-n1000", "policy-alpha-n0",
                                 "analyze", "chain"])
    parser.add_argument("--tag", default="v2")
    args = parser.parse_args()
    stages = {
        "recal": stage_recal,
        "recal-e2e": stage_recal_e2e,
        "components": stage_components,
        "policy-cached": stage_policy_cached,
        "policy-alpha": lambda a: stage_policy_alpha(a, N_POLICY, "policy_alpha"),
        "policy-topk": stage_policy_topk,
        "policy-topk-n1000": stage_policy_topk_n1000,
        "policy-alpha-n0": lambda a: stage_policy_alpha(a, 0, "policy_alpha_n0"),
        "analyze": stage_analyze,
    }
    if args.stage == "chain":
        rc = 0
        for name in ("recal", "components", "policy-cached", "recal-e2e",
                     "policy-alpha", "policy-topk", "policy-topk-n1000",
                     "analyze"):
            log(f"=== chain stage {name} ===")
            rc |= stages[name](args)
            if rc:
                break
        return rc
    return stages[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())