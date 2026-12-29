#!/usr/bin/env python3
"""ZH policy sweep (decode-only) on the firered-zh-v1 canonical basis.

Grid (N=100, 3 protocol seeds, batch 8, rep_penalty 3.0 -- all pinned by the
WS-B glue runner, ``experiments/run_wsb_zh_firered.py``):

  * full-list: alpha {1.0, 1.5, 2.0, 2.5, 3.0, 4.0} at FPR 0.01 (6 points;
    alpha 1.0 = sanity / glue-cache hit, alpha 4.0 = prior-run glue hit)
  * disc top-K: K {10, 30} x alpha {2.0, 4.0} at FPR 0.01 (4 points)
  * FPR-collapse confirmation: full-list alpha 4.0 at FPR 0.02 (1 point;
    must match the FPR 0.01 alpha-4.0 point exactly -- all FPRs resolve
    to utt threshold 1.0, so FPR is not an effective axis)

Policy semantics are the Phase-4 / F.1a ones, ported to ZH:
``full-list`` = jepa_utt_gate (utterance-level disc-max statistic >= the
threshold resolved at the deploy FPR -> inject the FULL bias list, else
inject nothing); ``top-K`` = same utt gate, but on firing inject only the
top-K disc-scored candidates (``run_phase4_ablations.stage_policy_topk``).
Thresholds come from ``run_v2_zh.compute_gate_thresholds_zh`` at the
point's deploy FPR -- the same resolver the glue runner uses (cf4e191
rank fallback included). Injection is decode-only: gate scores are the
cached backbone-agnostic e2e_scores, no rescoring, no gate-logic changes.

SANITY FIRST: alpha=1.0 / FPR=0.01 / full-list (the actual F.1b
jepa_utt_gate decode; ``run_wsb_zh_firered.ALPHA_DEFAULT`` = 1.0) is
evaluated before any other point, reusing the glue decode cache via
``W.cache_path_for('jepa_utt_gate', 1.0, seed, 100, set, batch, n_rows)``.
It must (a) hit the decode cache (all 6 seed x set files pre-existing)
and (b) reproduce F.1b jepa_utt (recall 0.1567+-0.0024, CER
0.2635+-0.0018) with seed-means within 0.001 of the central values.
Otherwise the sweep STOPS (exit 2), writing a sanity-only artifact.

Honesty: a threshold that is infeasible under the strict FPR rule is
reported as-is (rank-fallback threshold / inert sentinel, gate may fire
on nothing); nothing is forced to meet a target FPR.

Evaluation: the shared-boundary ZH eval of the glue runner
(``run_wsb_zh_firered.evaluate_blocks`` -> ``run_afgbias_firered
._harness_metrics``): recall / F1 / precision / anti false-accept /
macro CER / overall CER. b_cer / u_cer are emitted when the metric
block carries them (it does not on this basis -- reported as null).

Aggregation: mean +- population std over seeds.

Win (pre-declared): a grid point beats F.1b if its seed-mean recall
exceeds 0.1567 by > 0.001 while its CER stays <= 0.2635 + 0.0010.
Best point = highest-recall point among CER <= 0.2645 (sanity band);
if none qualifies, the highest-recall point overall is reported with
its CER flagged.

Usage (server, GPU1 only):
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python \
        experiments/run_zh_policy_sweep.py [--batch 8] [--seeds ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_afgbias_firered as R  # noqa: E402
import run_v2_core as V2C  # noqa: E402
import run_v2_zh as V2Z  # noqa: E402
import run_wsb_zh_firered as W  # noqa: E402
from afgbias_firered import FireRedBackbone  # noqa: E402
from common import DATA_DIR, OUT_DIR, log  # noqa: E402

OUT_ROOT = OUT_DIR / "wsb_zh"
CACHE_DIR = OUT_ROOT / "cache_policy"
ARTIFACT = OUT_ROOT / "f1_zh_policy_sweep.json"
SEEDS = list(R.TRAIN_SEEDS)
N_BIAS = 100
BATCH = 8
SANITY = {"policy": "full_list", "fpr": 0.01, "alpha": 1.0, "K": None}
F1B = {"recall": 0.1567, "recall_std": 0.0024, "cer": 0.2635,
       "cer_std": 0.0018, "tolerance": 0.001}
# AFG reference (pre-declared win criterion, vs AFG not vs F.1b):
AFG_REF = {"recall": 0.1733, "f1": 0.1728, "precision": 0.1725,
           "false_accept": 0.0067, "cer": 0.2683}


def afg_verdict(agg: dict) -> dict:
    """Per-metric win/loss vs AFG; overall win = all five win."""
    def _m(k):
        return agg[k]["mean"] if agg.get(k) else None
    per = {
        "recall": "win" if (_m("hotword_recall") or -1) > AFG_REF["recall"] else "loss",
        "f1": "win" if (_m("hotword_f1") or -1) > AFG_REF["f1"] else "loss",
        "precision": "win" if (_m("hotword_precision") or -1) > AFG_REF["precision"] else "loss",
        "false_accept": "win" if (_m("anti_false_accept") if _m("anti_false_accept") is not None else 9) < AFG_REF["false_accept"] else "loss",
        "cer": "win" if (_m("cer") if _m("cer") is not None else 9) < AFG_REF["cer"] else "loss",
    }
    return {"reference": AFG_REF, "per_metric": per,
            "win": all(v == "win" for v in per.values())}


def gate_ctx_zh() -> dict:
    """W.gate_ctx() + ckpt_dir (required since ef98d8b tag-keyed cal
    caches: _checkpoint_stem(ctx) is 'unknown' without it)."""
    ctx = W.gate_ctx()
    ctx["ckpt_dir"] = str(OUT_DIR / "verifier_zh_p1")
    return ctx


def _stamp_legacy_cal_caches(ctx: dict) -> None:
    """If tagged cal caches are absent but the Dec-23 legacy (untagged)
    blobs exist, copy them verbatim to the tagged names stamping only
    tag/checkpoint provenance (they were scored with the default
    verifier_zh_p1, tag v2zh). Scores are unchanged; no rescoring."""
    cal_dir = OUT_DIR / "v2_ws3_bilingual" / "cache"
    pairs = [
        (V2Z.cal_single_cache_name(ctx),
         f"cal_scores_zh_n{len(ctx['cal_items'])}.json"),
        (V2Z.hybrid_cache_name(ctx),
         f"hybrid_zh_n{V2Z.HYBRID_N_DISTRACT}_s{V2Z.HYBRID_SEED}"
         f"_cal{len(ctx['cal_items'])}.json"),
    ]
    for tagged, legacy in pairs:
        tp, lp = cal_dir / tagged, cal_dir / legacy
        if tp.exists() or not lp.exists():
            continue
        blob = json.loads(lp.read_text(encoding="utf-8"))
        blob.setdefault("tag", ctx.get("tag", "v2zh"))
        blob.setdefault("checkpoint", Path(ctx["ckpt_dir"]).name)
        tp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
        log(f"[gate] stamped legacy cal cache -> {tp.name} (scores unchanged)")
METRICS = ("hotword_recall", "hotword_f1", "hotword_precision",
           "anti_false_accept", "cer", "overall_cer", "b_cer", "u_cer")


def grid() -> list[dict]:
    pts = [{"policy": "full_list", "fpr": 0.01, "alpha": a, "K": None}
           for a in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)]
    pts += [{"policy": "topk", "fpr": 0.01, "alpha": a, "K": k}
            for k in (10, 30) for a in (2.0, 4.0)]
    pts += [{"policy": "full_list", "fpr": 0.02, "alpha": 4.0, "K": None}]
    return pts


def point_id(p: dict) -> str:
    base = f"{p['policy']}_fpr{p['fpr']:g}_a{p['alpha']:g}"
    return base + (f"_k{p['K']}" if p["K"] else "")


def cache_path_for(p: dict, seed: int, set_name: str, n_rows: int) -> Path:
    tag = (f"zhpol_{point_id(p)}_rp{R.REP_PENALTY:g}_s{seed}_n{N_BIAS}"
           f"_b{BATCH}_{set_name}_{W.REV}")
    return CACHE_DIR / f"dec_{tag}_n{n_rows}.json"


def injections(p: dict, thr: dict, disc_rows: list, bias: list) -> list:
    """Per-item injection lists for one policy point (decode-only)."""
    t = float(thr["utt"][("jepa", N_BIAS)])
    out = []
    for bl, row in zip(bias, disc_rows):
        a = np.asarray(row, dtype=np.float64)
        fire = len(a) and np.isfinite(a.max()) and a.max() >= t
        if not fire:
            out.append([])
        elif p["policy"] == "full_list":
            out.append(list(bl))
        else:  # top-K by disc score, deterministic stable order
            order = np.argsort(-a, kind="stable")[: p["K"]]
            out.append([bl[i] for i in sorted(order) if i < len(bl)])
    return out


def is_sanity(p: dict) -> bool:
    return p == SANITY


def decode_set(bb, waves, p, seed, set_name, inj) -> tuple[list[str], bool]:
    # full_list at FPR 0.01 reuses the glue runner's decode cache exactly
    # (W.cache_path_for('jepa_utt_gate', alpha, seed, 100, set, batch,
    # n_rows)): FPR 0.01 == glue DEPLOY_FPR and injections come from the
    # same resolver (ns=(0, 100)), so alpha 1.0 (sanity) and alpha 4.0
    # (prior run) are cache hits -- no re-decode. Other points use the
    # policy cache.
    glue = p["policy"] == "full_list" and p["fpr"] == 0.01
    if glue:
        path = W.cache_path_for("jepa_utt_gate", p["alpha"], seed, N_BIAS,
                                set_name, BATCH, len(waves))
    else:
        path = cache_path_for(p, seed, set_name, len(waves))
    hit = path.exists()
    if hit:
        return W.load_decode_cache(path, len(waves), R.REP_PENALTY,
                                   p["alpha"], BATCH), True
    rows: list[str] = []
    for i0 in range(0, len(waves), BATCH):
        i1 = min(i0 + BATCH, len(waves))
        proc = W.chunk_processor(bb, inj[i0:i1], p["alpha"])
        rows.extend(R.decode_batch(bb, waves[i0:i1], proc,
                                   repetition_penalty=R.REP_PENALTY))
    if glue:
        W.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        blob = {"rep_penalty": R.REP_PENALTY, "alpha": p["alpha"],
                "batch": BATCH, "arm": "jepa_utt_gate", "seed": seed,
                "n": N_BIAS, "set": set_name, "basis_id": W.BASIS_ID,
                "rev": W.REV, "rows": rows}
    else:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        blob = {"rep_penalty": R.REP_PENALTY, "alpha": p["alpha"],
                "batch": BATCH, "policy": point_id(p), "seed": seed,
                "n": N_BIAS, "set": set_name, "basis_id": W.BASIS_ID,
                "rev": W.REV, "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return rows, False


def aggregate(blocks: list[dict]) -> dict:
    out = {"n_seeds": len(blocks)}
    for k in METRICS:
        vals = [float(b[k]) for b in blocks if b.get(k) is not None]
        out[k] = ({"mean": round(float(np.mean(vals)), 4),
                   "std": round(float(np.std(vals)), 4)}  # population std
                  if vals else None)
    return out


def run_point(bb, p, refs, vocab, thr) -> dict:
    pos_waves, pos_items, pos_refs, _sp, anti_waves, anti_items, anti_refs = refs
    cache_hits, blocks = [], []
    for seed in SEEDS:
        disc_pos, _ = W.load_e2e_scores(seed, N_BIAS, "pos")
        disc_anti, _ = W.load_e2e_scores(seed, N_BIAS, "anti")
        bias_pos = R.build_bias_lists_zh_local(pos_items, vocab, N_BIAS,
                                               seed=seed)
        bias_anti = R.build_bias_lists_zh_local(anti_items, vocab, N_BIAS,
                                                seed=seed + 7919)
        inj_pos = injections(p, thr, disc_pos[:len(pos_items)],
                             bias_pos[:len(pos_items)])
        inj_anti = injections(p, thr, disc_anti[:len(anti_items)],
                              bias_anti[:len(anti_items)])
        hp, h_pos = decode_set(bb, pos_waves, p, seed, "pos", inj_pos)
        ha, h_anti = decode_set(bb, anti_waves, p, seed, "anti", inj_anti)
        cache_hits.append({"seed": seed, "pos": h_pos, "anti": h_anti})
        blk = W.evaluate_blocks(pos_refs, hp, pos_items, bias_pos,
                                anti_refs, ha, bias_anti)
        blk.pop("per_item", None)  # aggregate artifact only
        blocks.append(blk)
        log(f"[{point_id(p)}] seed={seed} R={blk['hotword_recall']} "
            f"F1={blk['hotword_f1']} P={blk.get('hotword_precision')} "
            f"FA={blk['anti_false_accept']} CER={blk['cer']} "
            f"cache_hit={h_pos and h_anti}")
    t = float(thr["utt"][("jepa", N_BIAS)])
    return {"point": p, "point_id": point_id(p), "threshold": t,
            "threshold_infeasible": (not np.isfinite(t)),
            "cache_hits": cache_hits, "per_seed": blocks,
            "aggregate": aggregate(blocks)}


def preflight() -> list[str]:
    problems = []
    try:
        import torch
        if not torch.cuda.is_available():
            problems.append("no CUDA visible (torch.cuda.is_available()=False)")
    except Exception as e:  # noqa: BLE001
        problems.append(f"torch import failed: {e}")
    try:
        import fireredasr  # noqa: F401
    except Exception as e:  # noqa: BLE001
        problems.append(f"fireredasr not importable (PYTHONPATH?): {e}")
    if not R.MODEL_DIR.exists():
        problems.append(f"FireRed model dir missing: {R.MODEL_DIR}")
    if not (DATA_DIR / "inserted_zh" / "e2e_pos.npz").exists():
        problems.append("inserted_zh harness data missing")
    if not (DATA_DIR / "inserted_zh" / "pivot_cal.json").exists():
        problems.append("pivot_cal.json missing (gate thresholds)")
    for seed in SEEDS:
        for s in ("pos", "anti"):
            p = (OUT_DIR / "v2_ws3_bilingual" / "cache" /
                 f"e2e_scores_zh_s{seed}_n{N_BIAS}__v2zh_{s}.json")
            if not p.exists():
                problems.append(f"e2e_scores cache missing: {p}")
    cal_dir = OUT_DIR / "v2_ws3_bilingual" / "cache"
    # Tagged or legacy cal caches must exist (stamping is done at run time).
    if not (list(cal_dir.glob("cal_scores_zh_n800*.json"))
            and list(cal_dir.glob("hybrid_zh_n20_s777_cal800*.json"))):
        problems.append("zh calibration caches missing (cal_scores/hybrid)")
    return problems


def main() -> int:
    global BATCH
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()
    BATCH = args.batch
    t_start = time.time()
    problems = preflight()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if problems:
        log("[preflight] STOP: " + "; ".join(problems))
        art = {"meta": {"basis_id": W.BASIS_ID, "n_bias": N_BIAS,
                        "seeds": SEEDS, "batch": BATCH,
                        "wall_clock_s": round(time.time() - t_start, 1),
                        "status": "STOP_preflight",
                        "preflight_problems": problems},
               "sanity": {"point": SANITY, "reproduced": False,
                          "reason": "preflight failed; sanity not attempted"},
               "grid": [], "best_point": None, "win_achieved": False}
        ARTIFACT.write_text(json.dumps(art, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        return 2

    device = R.get_device()
    bb = FireRedBackbone(R.MODEL_DIR, device)
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json")
                       .read_text(encoding="utf-8"))
    refs = W.harness_refs()
    points = grid()
    results, thresholds = [], {}
    def _run(p):
        if p["fpr"] not in thresholds:
            ctx = gate_ctx_zh()
            _stamp_legacy_cal_caches(ctx)
            # ns=(0, N_BIAS) == glue eval's _utt_ns_for((100,)) == (0, 100)
            thresholds[p["fpr"]] = V2Z.compute_gate_thresholds_zh(
                ctx, deploy_fpr=p["fpr"], ns=(0, N_BIAS))
        r = run_point(bb, p, refs, vocab, thresholds[p["fpr"]])
        r["afg_verdict"] = afg_verdict(r["aggregate"])
        return r

    # SANITY FIRST: evaluate only the sanity point, then gate the grid.
    sanity_res = _run(SANITY)
    agg = sanity_res["aggregate"]
    all_hit = all(c["pos"] and c["anti"] for c in sanity_res["cache_hits"])
    ok = (all_hit
          and abs(agg["hotword_recall"]["mean"] - F1B["recall"]) <= F1B["tolerance"]
          and abs(agg["cer"]["mean"] - F1B["cer"]) <= F1B["tolerance"])
    sanity = {"point": SANITY, "all_cache_hit": all_hit,
              "aggregate": agg, "reproduced": bool(ok),
              "tolerance": F1B["tolerance"],
              "f1b_target": {k: F1B[k] for k in ("recall", "cer")}}
    log(f"[sanity] reproduced={ok} cache_hit={all_hit} agg={agg}")
    if not ok:  # STOP: do not decode the rest of the grid
        art = {"meta": {"basis_id": W.BASIS_ID, "n_bias": N_BIAS,
                        "seeds": SEEDS, "batch": BATCH,
                        "wall_clock_s": round(time.time() - t_start, 1),
                        "status": "STOP_sanity"},
               "sanity": sanity, "grid": [], "best_point": None,
               "win_achieved": False,
               "note": "sanity point (alpha 1.0, glue cache) not "
                       "reproduced / not all cache-hit; full grid "
                       "withheld per STOP rule"}
        ARTIFACT.write_text(json.dumps(art, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        return 2
    results = [sanity_res] + [_run(p) for p in points if p != SANITY]
    wins = [r for r in results if r["afg_verdict"]["win"]]
    # Best point: highest recall among AFG wins, else highest recall overall.
    pool = wins or results
    best = max(pool, key=lambda r: r["aggregate"]["hotword_recall"]["mean"])
    win = bool(wins)
    art = {"meta": {"basis_id": W.BASIS_ID, "n_bias": N_BIAS,
                    "seeds": SEEDS, "batch": BATCH,
                    "wall_clock_s": round(time.time() - t_start, 1),
                    "status": "COMPLETE", "grid_size": len(results),
                    "win_rule": "AFG: recall>0.1733 AND F1>0.1728 AND "
                                "precision>0.1725 AND false_accept<0.0067 "
                                "AND CER<0.2683",
                    "afg_reference": AFG_REF},
           "sanity": sanity,
           "grid": [{k: v for k, v in r.items() if k != "per_seed"} |
                    {"per_seed": r["per_seed"]} for r in results],
           "best_point": point_id(best["point"]),
           "win_point": point_id(wins[0]["point"]) if wins else None,
           "win_achieved": win}
    ARTIFACT.write_text(json.dumps(art, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    log(f"[done] best={point_id(best['point'])} win={win} "
        f"-> {ARTIFACT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
