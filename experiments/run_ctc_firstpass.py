"""C2.3: CTC faithful-gate variant -- first-pass comparison (light, CPU).

WS-C C2.3 (pivot plan §5; audit §2.2(b)): the CTC-WS paper's precision-relevant
component omitted by the current ``ctc_ws_gate`` arm is the GREEDY-COMPARISON
false-accept suppression ("the spotted word only replaces the greedy
counterpart in its frame interval if it wins", Andrusenko et al. IS 2024,
arXiv:2406.07096). The audit's designated natural analog: compare candidate
CTC alignment scores against FIRST-PASS (unbiased Whisper) hypothesis
presence -- reusing the cached b0 first-pass hypotheses
(``hyps_b0_{set}_n{k}__v2.json`` under outputs/experiments/pivot_e2e/cache)
and the cached per-item CTC e2e score rows
(``ctc_e2e_s{seed}_n{N}__{set}.json`` under outputs/experiments/ws2/cache).

Variants compared (gate level, no decode -- light):
  - ``ctc_only``    the incumbent arm rule: score >= deploy threshold.
  - ``fp_exact``    X-LANCE-style pure filtering: candidate appears as a
                    first-pass token (exact, case-insensitive).
  - ``fp_fuzzy``    filtering with edit-distance <= tol (tol=1 for len>=5).
  - ``ctc_and_fp``  the faithful first-pass-comparison variant: fire iff the
                    CTC score passes AND the candidate fuzzy-matches the
                    first pass (conservative conjunctive analog).
  - ``ctc_and_notfp`` diagnostic: fires only on words ABSENT from the first
                    pass = the conversion-relevant subset (the recall
                    headroom biasing must actually capture).

Outputs (gitignored):
  outputs/experiments/ws2/ctc_firstpass/{results.json, summary.md, sweep.csv}

Run (server, CPU): ~/JEPA-Bias/.venv-gpu/bin/python experiments/run_ctc_firstpass.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common  # noqa: E402
import run_v2_core as v2  # noqa: E402

SEEDS = (20261221, 20261222, 20261223)
N_BIAS = (100, 500, 1000, 2000)
QUANTILE_GRID = (0.90, 0.95, 0.98, 0.99, 0.995, 0.999)
OUT_DIR = common.OUT_DIR / "ws2" / "ctc_firstpass"
WS2_CACHE = common.OUT_DIR / "ws2" / "cache"
B0_CACHE = common.OUT_DIR / "pivot_e2e" / "cache"
CTC_HYB = common.OUT_DIR / "ws2" / "ctc_hybrid.json"


def log(msg: str) -> None:
    print(f"[ctc-fp {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def edit_distance(a: str, b: str, cap: int = 2) -> int:
    """Levenshtein distance with early exit above ``cap``."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        best = cur[0]
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (ca != b[j - 1]))
            best = min(best, cur[j])
        if best > cap:
            return cap + 1
        prev = cur
    return prev[lb]


def tol_for(word: str) -> int:
    """Edit-distance tolerance: 1 for len >= 5, exact below (short words
    fuzzy-match too easily -- e.g. 'art' vs 'are')."""
    return 1 if len(word) >= 5 else 0


def fp_match(word: str, hyp_tokens: list[str], fuzzy: bool = True) -> bool:
    """First-pass presence: exact token match, or edit-distance <= tol."""
    w = word.lower()
    hyps = [str(t).lower() for t in hyp_tokens]
    if w in hyps:
        return True
    if not fuzzy:
        return False
    tol = tol_for(word)
    if tol == 0:
        return False
    return any(edit_distance(w, h, cap=tol) <= tol for h in hyps)


def load_b0(set_name: str, k: int) -> list[list[str]] | None:
    path = B0_CACHE / f"hyps_b0_{set_name}_n{k}__v2.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_ctc_rows(seed: int, n_bias: int, set_name: str) -> np.ndarray | None:
    path = WS2_CACHE / f"ctc_e2e_s{seed}_n{n_bias}__{set_name}.json"
    if not path.exists():
        return None
    blob = json.loads(path.read_text())
    rows = blob.get("rows")
    if rows is None:
        return None
    return np.asarray([np.asarray(r, dtype=np.float64) for r in rows],
                      dtype=object)


def analyze_split(bias: list[list[str]], rows, hyps: list[list[str]],
                  thr: float) -> dict:
    """Per-candidate fire statistics for one set at one threshold."""
    n_items = len(bias)
    fires = {"ctc": 0, "fp_exact": 0, "fp_fuzzy": 0,
             "and": 0, "ctc_notfp": 0}
    item_any = {k: 0 for k in fires}
    n_cand = 0
    for bl, row, hyp in zip(bias, rows, hyps):
        hyp = hyp or []
        item_fired = {k: False for k in fires}
        for w, s in zip(bl, row):
            n_cand += 1
            ctc = bool(s >= thr)
            fpe = fp_match(w, hyp, fuzzy=False)
            fpf = fp_match(w, hyp, fuzzy=True)
            fires["ctc"] += int(ctc)
            fires["fp_exact"] += int(fpe)
            fires["fp_fuzzy"] += int(fpf)
            fires["and"] += int(ctc and fpf)
            fires["ctc_notfp"] += int(ctc and not fpf)
            item_fired["ctc"] |= ctc
            item_fired["fp_exact"] |= fpe
            item_fired["fp_fuzzy"] |= fpf
            item_fired["and"] = item_fired["and"] or (ctc and fpf)
            item_fired["ctc_notfp"] |= (ctc and not fpf)
        for k, v in item_fired.items():
            item_any[k] += int(v)
    return {
        "n_items": n_items, "n_cand": n_cand,
        "cand_fire_rate": {k: round(v / max(n_cand, 1), 6)
                           for k, v in fires.items()},
        "item_any_fire_rate": {k: round(v / max(n_items, 1), 6)
                               for k, v in item_any.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--n-sweep", default=",".join(str(n) for n in N_BIAS))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    ns = [int(n) for n in args.n_sweep.split(",")]

    vargs = argparse.Namespace(tag="ws2fp", limit_pos=None, limit_anti=None,
                               checkpoint_dir=None)
    ctx = v2.build_ctx(vargs, need_model=False, need_asr=False)
    n_pos_total, n_anti_total = len(ctx["pos_waves"]), len(ctx["anti_waves"])
    log(f"ctx: pos={n_pos_total} anti={n_anti_total}")

    hyb = json.loads(CTC_HYB.read_text()) if CTC_HYB.exists() else {}
    thr_deploy = hyb.get("threshold_deploy_fpr")
    log(f"deploy threshold (1% hybrid FPR): {thr_deploy}")

    results: dict = {
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": seeds, "n_bias": ns,
            "deploy_threshold": thr_deploy,
            "quantile_grid": list(QUANTILE_GRID),
            "sources": {
                "ctc_scores": "ws2/cache/ctc_e2e_s{seed}_n{N}__{set}.json",
                "first_pass": "pivot_e2e/cache/hyps_b0_{set}_n{k}__v2.json",
            },
            "fuzzy_rule": "edit_distance <= 1 for len(word) >= 5 else exact",
            "sweep_note": "IN-SAMPLE tradeoff illustration: sweep thresholds "
                          "are quantiles of the eval anti pool, FA reported "
                          "on the same pool (optimistic). Headline rests on "
                          "the deploy-threshold table (ctc_hybrid.json).",
        },
        "by_seed_n": {},
        "sweep": [],
        "skipped": [],
    }

    # ---- per (seed, N) analysis at the deploy threshold ------------------
    for seed in seeds:
        for n_bias in ns:
            k_pos, k_anti = v2.subset_for(n_bias, n_pos_total, n_anti_total)
            bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n_bias, ctx)
            bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
            rows_pos = load_ctc_rows(seed, n_bias, "pos")
            rows_anti = load_ctc_rows(seed, n_bias, "anti")
            hyps_pos = load_b0("pos", k_pos)
            hyps_anti = load_b0("anti", k_anti)
            if rows_pos is None or rows_anti is None or hyps_pos is None \
                    or hyps_anti is None:
                results["skipped"].append(
                    {"seed": seed, "n": n_bias,
                     "missing": [n for n, x in
                                 (("ctc_pos", rows_pos), ("ctc_anti", rows_anti),
                                  ("b0_pos", hyps_pos), ("b0_anti", hyps_anti))
                                 if x is None]})
                log(f"seed={seed} N={n_bias}: skipped (missing cache)")
                continue
            # sanity: true word is index 0 of each pos bias list
            true_words = [str(it.get("word", "")) for it in
                          ctx["pos_items"][:k_pos]]
            idx0_ok = sum(1 for w, bl in zip(true_words, bias_pos)
                          if bl and bl[0].lower() == w.lower())
            entry: dict = {
                "k_pos": k_pos, "k_anti": k_anti,
                "true_word_at_index0": f"{idx0_ok}/{k_pos}",
            }
            if thr_deploy is not None:
                entry["deploy"] = {
                    "pos": analyze_split(bias_pos, rows_pos, hyps_pos,
                                         thr_deploy),
                    "anti": analyze_split(bias_anti, rows_anti, hyps_anti,
                                          thr_deploy),
                }
                # true-hotword-specific recall proxies (pos, index 0)
                rec = {"ctc": 0, "fp_exact": 0, "fp_fuzzy": 0, "and": 0,
                       "ctc_notfp": 0}
                for w, row, hyp in zip(true_words, rows_pos, hyps_pos):
                    if row is None or len(row) == 0:
                        continue
                    s = row[0]
                    ctc = bool(s >= thr_deploy)
                    fpe = fp_match(w, hyp or [], fuzzy=False)
                    fpf = fp_match(w, hyp or [], fuzzy=True)
                    rec["ctc"] += int(ctc)
                    rec["fp_exact"] += int(fpe)
                    rec["fp_fuzzy"] += int(fpf)
                    rec["and"] += int(ctc and fpf)
                    rec["ctc_notfp"] += int(ctc and not fpf)
                entry["true_hotword"] = {
                    k: round(v / max(k_pos, 1), 4) for k, v in rec.items()}
            results["by_seed_n"][f"{seed}_{n_bias}"] = entry
            log(f"seed={seed} N={n_bias}: done (k={k_pos}/{k_anti})")

    # ---- threshold sweep (tradeoff curves), pooled over seeds ------------
    # IN-SAMPLE: thresholds are quantiles of the EVAL anti pool itself,
    # then FA is reported on that same pool -- optimistic by construction.
    # Illustration only; the headline rests on the deploy-threshold table
    # above (threshold from ctc_hybrid.json, independent of this pool).
    # True hotword = index 0 of each pos bias list (build_bias_lists protocol;
    # verified per cell by true_word_at_index0 above).
    anti_pool: list[float] = []
    pos_cells: list[tuple[list, object, list]] = []
    anti_cells: list[tuple[list, object, list]] = []
    for seed in seeds:
        for n_bias in ns:
            k_pos, k_anti = v2.subset_for(n_bias, n_pos_total, n_anti_total)
            bias_pos, bias_anti, _ = v2.bias_lists_for(seed, n_bias, ctx)
            bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
            rows_pos = load_ctc_rows(seed, n_bias, "pos")
            rows_anti = load_ctc_rows(seed, n_bias, "anti")
            hyps_pos = load_b0("pos", k_pos)
            hyps_anti = load_b0("anti", k_anti)
            if rows_pos is None or rows_anti is None or hyps_pos is None \
                or hyps_anti is None:
                continue
            pos_cells.append((bias_pos, rows_pos, hyps_pos))
            anti_cells.append((bias_anti, rows_anti, hyps_anti))
            for row in rows_anti:
                anti_pool.extend(float(v) for v in row)
    anti_scores = np.asarray(anti_pool)
    log(f"anti candidate pool: {anti_scores.size} scores")

    def _true_word_stats(bias, rows, hyps, thr):
        """True-hotword (index 0) fire rates + anti item/cand FA at thr."""
        rec = {"ctc": 0, "fp_fuzzy": 0, "and": 0, "ctc_notfp": 0}
        n = 0
        for bl, row, hyp in zip(bias, rows, hyps):
            if row is None or len(row) == 0:
                continue
            n += 1
            w = bl[0]
            ctc = bool(row[0] >= thr)
            fpf = fp_match(w, hyp or [], fuzzy=True)
            rec["ctc"] += int(ctc)
            rec["fp_fuzzy"] += int(fpf)
            rec["and"] += int(ctc and fpf)
            rec["ctc_notfp"] += int(ctc and not fpf)
        return {k: v / max(n, 1) for k, v in rec.items()}, n

    for q in QUANTILE_GRID:
        thr = float(np.quantile(anti_scores, q))
        row: dict = {"quantile": q, "threshold": round(thr, 6)}
        rec_acc: dict = {"ctc": [], "fp_fuzzy": [], "and": [], "ctc_notfp": []}
        anti_item = {"ctc": [], "and": [], "fp_fuzzy": []}
        anti_cand = {"ctc": [], "and": []}
        for bias, rows, hyps in pos_cells:
            st, _n = _true_word_stats(bias, rows, hyps, thr)
            for k in rec_acc:
                rec_acc[k].append(st[k])
        for bias, rows, hyps in anti_cells:
            st = analyze_split(bias, rows, hyps, thr)
            anti_item["ctc"].append(st["item_any_fire_rate"]["ctc"])
            anti_item["and"].append(st["item_any_fire_rate"]["and"])
            anti_item["fp_fuzzy"].append(st["item_any_fire_rate"]["fp_fuzzy"])
            anti_cand["ctc"].append(st["cand_fire_rate"]["ctc"])
            anti_cand["and"].append(st["cand_fire_rate"]["and"])
        for k, vals in rec_acc.items():
            row[f"pos_recall_{k}"] = round(float(np.mean(vals)), 6)
        for k, vals in anti_item.items():
            row[f"anti_item_fa_{k}"] = round(float(np.mean(vals)), 6)
        for k, vals in anti_cand.items():
            row[f"anti_cand_fpr_{k}"] = round(float(np.mean(vals)), 6)
        results["sweep"].append(row)
        log(f"sweep q={q}: thr={thr:.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))

    # ---- summary rendering ------------------------------------------------
    lines = ["# C2.3 CTC first-pass comparison (light, gate level)", ""]
    lines.append(f"deploy threshold (1% hybrid FPR): {thr_deploy}")
    lines.append("\n## Per (seed, N) at deploy threshold\n")
    lines.append("| seed | N | true@idx0 | pos recall ctc | pos recall fp_fuzzy | "
                 "pos recall ctc&fp | pos ctc&¬fp | anti item FA ctc | "
                 "anti item FA ctc&fp |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for key, e in results["by_seed_n"].items():
        d = e.get("deploy")
        if not d:
            continue
        seed, n = key.split("_")
        twh = e.get("true_hotword", {})
        lines.append(
            f"| {seed} | {n} | {e['true_word_at_index0']} | "
            f"{twh.get('ctc')} | "
            f"{twh.get('fp_fuzzy')} | "
            f"{twh.get('and')} | "
            f"{twh.get('ctc_notfp')} | "
            f"{d['anti']['item_any_fire_rate']['ctc']} | "
            f"{d['anti']['item_any_fire_rate']['and']} |")
    lines.append("\n## Threshold sweep — IN-SAMPLE tradeoff illustration "
                 "(thresholds derived from the eval anti pool, FA reported "
                 "on the same pool; optimistic by construction)\n")
    lines.append("| q | thr | recall ctc | recall fp_fuzzy | recall ctc&fp | "
                 "recall ctc&¬fp | anti item FA ctc | anti item FA ctc&fp | "
                 "anti cand FPR ctc |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in results["sweep"]:
        lines.append(
            f"| {r['quantile']} | {r['threshold']:.4f} | "
            f"{r.get('pos_recall_ctc')} | {r.get('pos_recall_fp_fuzzy')} | "
            f"{r.get('pos_recall_and')} | {r.get('pos_recall_ctc_notfp')} | "
            f"{r.get('anti_item_fa_ctc')} | {r.get('anti_item_fa_and')} | "
            f"{r.get('anti_cand_fpr_ctc')} |")
    if results["skipped"]:
        lines.append(f"\nSkipped cells: {json.dumps(results['skipped'])}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")

    import csv
    with open(out_dir / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results["sweep"][0].keys()))
        w.writeheader()
        w.writerows(results["sweep"])
    log(f"done -> {out_dir}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())