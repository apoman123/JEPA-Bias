"""WS-C C2.1: LM arm enhancement -- beta grid extension + anti-inclusive
selection + magnitude-match / recall-vs-FA tradeoff curves (EN).

Audit §2.1 faithful-version requirements addressed here:
  (b) "Extend the beta grid beyond 8; select on a subset that includes
      enough anti items to make anti_FA informative; report
      beta-sensitivity." -- the incumbent selection (lm_beta.json) used
      grid {1,2,4,8} on 30 pos / 15 anti @ n_bias=10 where anti_FA=0
      everywhere -> the criterion degenerated to F1-max and beta=8.0 was
      picked AT THE GRID BOUNDARY (F1 still rising: .133/.167/.167/.336).
      This runner: grid {1,2,4,8,12,16,24,32}, subset 60 pos / 60 anti
      (anti-inclusive) @ n_bias=50, same criterion (hotword_f1 -
      anti_false_accept, tie-break f1), per-beta curve saved.
  (c) "Magnitude-match (alpha=4 for all arms) or report
      recall-vs-false-accept curves per method instead of single
      points." -- BOTH, with the magnitude-match claim stated
      precisely: this is a MAXIMUM-magnitude match (beta_max = alpha).
      LM arms inject ``beta * w(word)`` with ``w in [0.05, 1]``
      (ws2_arms.lm_rel_weights), so the effective magnitude is
      ``beta * w <= alpha`` and only the maximum (w=1 words) matches
      the uniform alpha=4 injected by gated/always_boost arms. At
      N=0 the single-word list forces w=1, so any beta=alpha equality
      there is arithmetically forced, not evidence. The full stage
      therefore reports the mean effective magnitude (beta * w,
      averaged over all bias-list words) per N alongside recall/FA.
      Selection replicates over >=2 seeds via --select-seeds (Wave 2
      GPU run; see stage_select).

Stages:
  select  anti-inclusive beta grid on the subset (light).
  full    full-protocol magnitude-matched run at beta=4.0 (light, ~1h).
  all     both + summary rendering.

Run (server): CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python
experiments/run_ws2_lm_beta.py --stage all --seeds 20261221
Outputs: outputs/experiments/ws2/lm_beta_en/{select.json,full.json,
summary.md,beta_curve.csv}; log logs/planrem_lm_beta.log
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
import run_pivot_e2e as rpe  # noqa: E402
import run_v2_core as v2  # noqa: E402
import ws2_arms as ws2  # noqa: E402

OUT_DIR = common.OUT_DIR / "ws2" / "lm_beta_en"
WS2_CACHE = common.OUT_DIR / "ws2" / "cache"
BETA_GRID = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
SELECT_N_POS, SELECT_N_ANTI, SELECT_N_BIAS, SELECT_SEED = 60, 60, 50, 31
MAGNITUDE_MATCH_BETA = v2.ALPHA_GATE_DEFAULT  # 4.0
FULL_N_SWEEP = (0, 100, 500, 1000, 2000)


def log(msg: str) -> None:
    print(f"[lm-beta {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _ws2_hyps_cache(asr, seed: int, n_bias: int, set_name: str, waves: list,
                    lists: list, beta: float, weights, hyps_first: list,
                    no_cache: bool = False) -> list:
    """ws2 arm decode cache (naming mirrors run_ws2_sota._hyps_cached with
    arm_tag='ws2lm' so existing beta=8 caches are shared; beta=4.0 lands
    in new a4.0 files)."""
    path = WS2_CACHE / (f"hyps_ws2lm_s{seed}_n{n_bias}__{set_name}"
                        f"_a{beta:g}.json")
    if path.exists() and not no_cache:
        return v2.load_json(path)
    if not any(lists):
        hyps = hyps_first  # empty injection == unbiased first pass
    else:
        hyps, _t = asr.transcribe(waves, lists, alpha_gate=beta,
                                  batch_size=8, word_weights_per_item=weights)
    v2.save_json(path, hyps)
    log(f"decoded {len(waves)} {set_name} items beta={beta} N={n_bias}")
    return hyps


def _en_ctx(args: argparse.Namespace) -> dict:
    ctx = v2.build_ctx(args, need_model=False, need_asr=True)
    ctx["lm_scores"] = ws2.load_or_build_lm_scores()
    return ctx


def _select_one_seed(ctx: dict, select_seed: int, args) -> dict:
    asr, vocab, lm = ctx["asr"], ctx["vocab"], ctx["lm_scores"]
    pos_items = ctx["pos_items"][:SELECT_N_POS]
    anti_items = ctx["anti_items"][:SELECT_N_ANTI]
    pos_w = ctx["pos_waves"][:SELECT_N_POS]
    anti_w = ctx["anti_waves"][:SELECT_N_ANTI]
    pos_refs = ctx["pos_refs"][:SELECT_N_POS]
    anti_refs = ctx["anti_refs"][:SELECT_N_ANTI]
    from run_e2e import build_bias_lists
    bias_pos = build_bias_lists(pos_items, vocab, SELECT_N_BIAS,
                                seed=select_seed)
    bias_anti = build_bias_lists(anti_items, vocab, SELECT_N_BIAS,
                                 seed=select_seed + 1)
    hyps_pos0 = rpe.first_pass_hypotheses(asr, pos_w,
                                          f"b0_pos_n{SELECT_N_POS}__v2")
    hyps_anti0 = rpe.first_pass_hypotheses(asr, anti_w,
                                           f"b0_anti_n{SELECT_N_ANTI}__v2")
    log(f"select seed={select_seed}: {SELECT_N_POS} pos / "
        f"{SELECT_N_ANTI} anti, n_bias={SELECT_N_BIAS}, grid={BETA_GRID}")
    results: dict = {"meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_pos": SELECT_N_POS, "n_anti": SELECT_N_ANTI,
        "n_bias": SELECT_N_BIAS, "seed": select_seed,
        "grid": list(BETA_GRID),
        "criterion": "hotword_f1 - anti_false_accept (tie-break f1) -- "
                     "anti-inclusive subset (audit §2.1(b)); incumbent was "
                     "30/15 @ n_bias=10 (anti_FA=0 everywhere -> degenerate)",
    }, "by_beta": []}
    best = None
    for beta in BETA_GRID:
        ww_pos = [ws2.lm_rel_weights(bl, lm) for bl in bias_pos]
        ww_anti = [ws2.lm_rel_weights(bl, lm) for bl in bias_anti]
        # Selection-subset caches are namespaced by n_bias=50 (no collision
        # with the harness N sweep).
        hp = _ws2_hyps_cache(asr, select_seed, SELECT_N_BIAS, "pos", pos_w,
                             bias_pos, beta, ww_pos, hyps_pos0, args.no_cache)
        ha = _ws2_hyps_cache(asr, select_seed, SELECT_N_BIAS, "anti", anti_w,
                             bias_anti, beta, ww_anti, hyps_anti0,
                             args.no_cache)
        m_pos = rpe.evaluate_block("grid", pos_refs, hp, pos_items, bias_pos,
                                   None, [], [], [], [], None)
        m_anti = rpe.evaluate_block("grid", [], [], [], [], None, anti_refs,
                                    ha, anti_items, bias_anti, None)
        key = (m_pos["hotword_f1"] - m_anti["anti_false_accept"],
               m_pos["hotword_f1"])
        row = {"beta": beta, "f1": m_pos["hotword_f1"],
               "recall": m_pos["hotword_recall"],
               "anti_fa": m_anti["anti_false_accept"],
               "b_wer": m_pos.get("b_wer"),
               "criterion": round(key[0], 6)}
        results["by_beta"].append(row)
        log(f"seed={select_seed} beta={beta}: F1={row['f1']} "
            f"recall={row['recall']} anti_fa={row['anti_fa']} "
            f"b_wer={row['b_wer']}")
        if best is None or key > best[0]:
            best = (key, beta)
    results["selected_beta"] = float(best[1])
    results["selected_at_grid_boundary"] = bool(best[1] == max(BETA_GRID))
    return results


def stage_select(args: argparse.Namespace) -> int:
    """Beta selection over >=1 seeds (Wave 2: pass --select-seeds with
    >=2 seeds). Single-seed behaviour is unchanged (select.json in the
    per-seed format). With multiple seeds, writes per-seed detail to
    select_replication.json and an aggregate select.json (mean curve +
    consensus selected_beta = modal per-seed selection, ties broken by
    mean criterion) so stage_full/_render_summary keep working."""
    ctx = _en_ctx(args)
    seeds = getattr(args, "select_seeds", None) or [SELECT_SEED]
    per_seed = [_select_one_seed(ctx, s, args) for s in seeds]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if len(seeds) == 1:
        (OUT_DIR / "select.json").write_text(json.dumps(per_seed[0], indent=1))
        rows = per_seed[0]["by_beta"]
        import csv
        with open(OUT_DIR / "beta_curve.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        log(f"selected beta={per_seed[0]['selected_beta']} "
            f"(boundary={per_seed[0]['selected_at_grid_boundary']})")
        return 0
    # Replication aggregate.
    from collections import Counter
    counts = Counter(r["selected_beta"] for r in per_seed)
    top = counts.most_common()
    winners = [b for b, c in top if c == top[0][1]]
    if len(winners) == 1:
        consensus = winners[0]
    else:  # tie in vote counts: break by mean criterion at each candidate
        def _mean_crit(b):
            return float(np.mean([next(r for r in ps["by_beta"]
                                        if r["beta"] == b)["criterion"]
                                   for ps in per_seed]))
        consensus = max(winners, key=_mean_crit)
    mean_rows = []
    for beta in BETA_GRID:
        rs = [next(r for r in ps["by_beta"] if r["beta"] == beta)
              for ps in per_seed]
        mean_rows.append({"beta": beta,
                          "f1": round(float(np.mean([r["f1"] for r in rs])), 6),
                          "recall": round(float(np.mean([r["recall"] for r in rs])), 6),
                          "anti_fa": round(float(np.mean([r["anti_fa"] for r in rs])), 6),
                          "b_wer": round(float(np.mean([r["b_wer"] for r in rs])), 6)
                          if all(r.get("b_wer") is not None for r in rs) else None,
                          "criterion": round(float(np.mean([r["criterion"] for r in rs])), 6)})
    aggregate = {"meta": {"created_utc": datetime.now(timezone.utc).isoformat(),
                          "seeds": seeds, "n_pos": SELECT_N_POS,
                          "n_anti": SELECT_N_ANTI, "n_bias": SELECT_N_BIAS,
                          "grid": list(BETA_GRID),
                          "replication": True,
                          "consensus": "modal per-seed selected_beta; "
                                       "vote ties broken by mean criterion"},
                 "by_beta": mean_rows,
                 "selected_beta": float(consensus),
                 "selected_at_grid_boundary": bool(consensus == max(BETA_GRID)),
                 "by_seed": [{"seed": ps["meta"]["seed"],
                              "selected_beta": ps["selected_beta"],
                              "selected_at_grid_boundary":
                                  ps["selected_at_grid_boundary"]}
                             for ps in per_seed]}
    (OUT_DIR / "select.json").write_text(json.dumps(aggregate, indent=1))
    (OUT_DIR / "select_replication.json").write_text(
        json.dumps({"seeds": seeds, "consensus_beta": float(consensus),
                    "per_seed": per_seed}, indent=1))
    import csv
    with open(OUT_DIR / "beta_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mean_rows[0].keys()))
        w.writeheader()
        w.writerows(mean_rows)
    log(f"replication: per-seed "
        f"{[(ps['meta']['seed'], ps['selected_beta']) for ps in per_seed]} "
        f"-> consensus beta={consensus}")
    return 0


def stage_full(args: argparse.Namespace) -> int:
    ctx = _en_ctx(args)
    asr, vocab, lm = ctx["asr"], ctx["vocab"], ctx["lm_scores"]
    seed = args.seeds[0]
    if getattr(args, "betas", ""):
        betas = sorted({float(x) for x in args.betas.split(",")})
    else:
        betas = [MAGNITUDE_MATCH_BETA]
        # beta=8.0 is cache-hit territory (the recorded ws2 runs decoded it) --
        # a free same-protocol reproduction row. A selected beta outside {4, 8}
        # is covered by the selection curve (select.json), not re-decoded full.
        sel_path = OUT_DIR / "select.json"
        if sel_path.exists():
            sel = json.loads(sel_path.read_text())
            if float(sel["selected_beta"]) in (4.0, 8.0):
                betas.append(float(sel["selected_beta"]))
        betas = sorted(set(betas) | {8.0})
    ns_sweep = ([int(x) for x in args.full_n_sweep.split(",")]
                if getattr(args, "full_n_sweep", "") else list(FULL_N_SWEEP))
    # MERGE semantics: keep existing rows (other betas / other N cells) in
    # full.json -- a --betas extension run must not destroy the completed
    # magnitude-match results.
    results: dict = {"meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "betas": betas, "n_sweep": ns_sweep,
        "magnitude_match_beta": MAGNITUDE_MATCH_BETA,
        "protocol": "full EN harness sets + bias_lists_for protocol; "
                    "compared against recorded ws2 beta=8 results",
    }, "by_n": {}}
    prev_full = OUT_DIR / "full.json"
    if prev_full.exists():
        try:
            old = json.loads(prev_full.read_text())
            results["by_n"] = old.get("by_n", {})
        except Exception:  # noqa: BLE001
            pass
    for n_bias in ns_sweep:
        k_pos, k_anti = v2.subset_for(n_bias, len(ctx["pos_waves"]),
                                      len(ctx["anti_waves"]))
        pos_w, anti_w = ctx["pos_waves"][:k_pos], ctx["anti_waves"][:k_anti]
        pos_items = ctx["pos_items"][:k_pos]
        anti_items = ctx["anti_items"][:k_anti]
        pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
        bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n_bias, ctx)
        bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
        hyps_pos0 = rpe.first_pass_hypotheses(asr, pos_w,
                                              f"b0_pos_n{k_pos}__v2")
        hyps_anti0 = rpe.first_pass_hypotheses(asr, anti_w,
                                               f"b0_anti_n{k_anti}__v2")
        block: dict = dict(results["by_n"].get(str(n_bias), {}))
        for beta in betas:
            ww_pos = [ws2.lm_rel_weights(bl, lm) for bl in bias_pos]
            ww_anti = [ws2.lm_rel_weights(bl, lm) for bl in bias_anti]
            # Mean effective magnitude: mean of beta * w(word) over every
            # bias-list word (pos + anti). This is <= beta (w <= 1) and
            # is the quantity comparable to uniform-alpha arms; beta is
            # only the maximum.
            _eff = [beta * w for ww in (*ww_pos, *ww_anti) for w in ww.values()]
            mean_eff_mag = round(float(np.mean(_eff)), 6) if _eff else None
            hp = _ws2_hyps_cache(asr, seed, n_bias, "pos", pos_w, bias_pos,
                                 beta, ww_pos, hyps_pos0, args.no_cache)
            ha = _ws2_hyps_cache(asr, seed, n_bias, "anti", anti_w,
                                 bias_anti, beta, ww_anti, hyps_anti0,
                                 args.no_cache)
            b = rpe.evaluate_block(f"lm_shallow_fusion_b{beta:g}", pos_refs,
                                   hp, pos_items, bias_pos, None, anti_refs,
                                   ha, anti_items, bias_anti, None)
            block[f"beta_{beta:g}"] = {k: v for k, v in b.items()
                                       if k != "per_item"}
            # Maximum-magnitude match only: record the mean effective
            # magnitude (beta * w) so beta=alpha is not read as uniform.
            block[f"beta_{beta:g}"]["mean_effective_magnitude"] = mean_eff_mag
            log(f"full N={n_bias} beta={beta}: recall={b['hotword_recall']} "
                f"anti_fa={b['anti_false_accept']} f1={b['hotword_f1']}")
        results["by_n"][str(n_bias)] = block
    # comparison vs recorded ws2 results (beta=8, seed)
    rec_path = common.OUT_DIR / "ws2" / f"ws2_results_s{seed}__ws2.json"
    if rec_path.exists():
        prev = json.loads(rec_path.read_text())
        comp = {}
        for n_s, blk in prev.get("seed_results", {}).items():
            if n_s not in results["by_n"]:
                continue
            comp[n_s] = {}
            for arm in ("lm_shallow_fusion", "jepa_word_gate",
                        "jepa_utt_gate", "always_boost", "no_gate"):
                if arm in blk:
                    comp[n_s][arm] = {
                        k: v for k, v in blk[arm].items()
                        if k in ("hotword_recall", "hotword_f1",
                                 "anti_false_accept", "b_wer", "u_wer",
                                 "overall_wer")}
        results["comparison_recorded_arms"] = comp
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "full.json").write_text(json.dumps(results, indent=1))
    _render_summary(results)
    return 0


def _render_summary(full: dict) -> None:
    lines = ["# C2.1 LM-arm enhancement (EN): beta grid + magnitude match", ""]
    sel_path = OUT_DIR / "select.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
        lines += ["## Anti-inclusive beta selection "
                  f"({SELECT_N_POS}/{SELECT_N_ANTI} @ n_bias="
                  f"{SELECT_N_BIAS})", "",
                  "| beta | F1 | recall | anti_fa | b_wer | criterion |",
                  "|---|---|---|---|---|---|"]
        for r in sel["by_beta"]:
            lines.append(f"| {r['beta']:g} | {r['f1']} | {r['recall']} | "
                         f"{r['anti_fa']} | {r.get('b_wer')} | "
                         f"{r['criterion']} |")
        lines.append(f"\nselected beta = {sel['selected_beta']:g} "
                     f"(grid boundary: {sel['selected_at_grid_boundary']})")
        if sel.get("meta", {}).get("replication"):
            lines.append(" (replication consensus over seeds "
                         f"{sel['meta'].get('seeds')}: "
                         f"{sel.get('by_seed')})")
        lines.append("")
    lines += ["## Full-protocol runs (seed in meta) -- maximum-magnitude "
              "match only (beta_max = alpha; mean_effective_magnitude = "
              "mean of beta*w over bias-list words)", "",
              "| N | beta | recall | F1 | anti_fa | b_wer | u_wer | "
              "overall_wer | mean_effective_magnitude |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n_s, block in full["by_n"].items():
        for bkey, b in block.items():
            lines.append(f"| {n_s} | {bkey} | {b.get('hotword_recall')} | "
                         f"{b.get('hotword_f1')} | "
                         f"{b.get('anti_false_accept')} | {b.get('b_wer')} | "
                         f"{b.get('u_wer')} | {b.get('overall_wer')} | "
                         f"{b.get('mean_effective_magnitude')} |")
    comp = full.get("comparison_recorded_arms", {})
    if comp:
        lines += ["", "## Comparison vs recorded arms (same seed)", "",
                  "| N | arm | recall | F1 | anti_fa | b_wer |",
                  "|---|---|---|---|---|---|"]
        for n_s, arms in comp.items():
            for arm, m in arms.items():
                lines.append(f"| {n_s} | {arm} | {m.get('hotword_recall')} | "
                             f"{m.get('hotword_f1')} | "
                             f"{m.get('anti_false_accept')} | "
                             f"{m.get('b_wer')} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    log(f"summary -> {OUT_DIR / 'summary.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all",
                    choices=("select", "full", "all"))
    ap.add_argument("--seeds", default="20261221")
    ap.add_argument("--limit-pos", type=int, default=None)
    ap.add_argument("--limit-anti", type=int, default=None)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--betas", default="",
                    help="comma-separated beta override for --stage full "
                         "(merge semantics: existing rows preserved)")
    ap.add_argument("--full-n-sweep", default="",
                    help="comma-separated N override for --stage full")
    ap.add_argument("--select-seeds", default="",
                    help="comma-separated >=2 seeds for --stage select "
                         "replication (Wave 2); default: single SELECT_SEED")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",")]
    args.select_seeds = ([int(s) for s in args.select_seeds.split(",")]
                         if args.select_seeds else None)
    args.tag = "ws2lm-beta"
    if args.stage in ("select", "all"):
        stage_select(args)
    if args.stage in ("full", "all"):
        stage_full(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())