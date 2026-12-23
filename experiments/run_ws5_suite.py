"""WS5 full evaluation suite (docs/V2_FULL_EXPERIMENT_PROGRAM.md WS5).

Stages
------
protocol   (CPU)  S5.1 cbias-style unified protocol: per-item bias lists
                 (fixed base model + fixed vocab construction + fixed
                 distractor seeds) scored through the extended
                 ``prever_bias.eval.cbias_harness`` over the REAL v2 e2e
                 sets. Hypotheses are replayed from the cached v2/phase-4
                 decode artifacts (same frozen Whisper-large-v3, same
                 injection policy) -- no re-decode; the harness recomputes
                 the unified metric set (wer, b_wer, u_wer, anti_context,
                 occurrence_ker, hotword_recall, hotword_f1) per
                 (arm, N, seed) and aggregates mean/std across seeds.
conditions (CPU)  S5.1 condition-alignment ledger: the v2 protocol RunSpec
                 checked against every profile in
                 configs/experiment_conditions.yaml via
                 ``prever_bias.eval.conditions`` -- violations reported
                 honestly (greedy-only decoding, distractor sweep capped by
                 the 1500-word pool), never massaged.
rtf        (GPU)  S5.2 real-time-factor latency of the gated decode: timed
                 decode passes (no-gate / always-boost / jepa-utt-gate with
                 cached injection lists) at N=100 and N=1000 on a declared
                 subset, plus a disc-head scoring-latency probe and the
                 resulting gated-pipeline RTF. Yields GPU1 while siblings
                 run.
audit      (CPU)  S5.2 metric-implementation audit against
                 configs/eval_protocol.yaml: implemented / measured-here /
                 pending-with-reason for every listed metric.
analyze    (CPU)  Merge -> ws5_summary.md (+ tidy CSVs).

Usage (server):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws5_suite.py --stage analyze
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_v2_core as v2
import run_pivot_e2e as rpe
from common import OUT_DIR, log
from run_phase4_ablations import P4_CACHE, gpu_snapshot, gpu_wait

from prever_bias.eval.cbias_harness import ProtocolConfig, Sample, run_protocol
from prever_bias.eval.conditions import RunSpec, check_alignment, load_profiles

WS5_DIR = OUT_DIR / "v2_ws5_suite"
REPO = Path(__file__).resolve().parents[1]

UNIFIED_ARMS = v2.ARMS
RECAL_ARMS_N1000 = ("jepa_utt_gate_recal_rank1pct", "jepa_utt_gate_recal_strict5pct")
RTF_N_SMALL = 24   # items timed at N=100
RTF_N_LARGE = 12   # items timed at N=1000
RTF_SEED = 20261221
SCORING_PROBE_ITEMS = 4


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ensure() -> None:
    WS5_DIR.mkdir(parents=True, exist_ok=True)


def _save(path: Path, obj: object) -> None:
    v2.save_json(path, obj)


def _cached_hyps_path(arm: str, seed: int, n: int, set_name: str,
                      k: int) -> Path | None:
    """Locate the cached hypothesis file for one (arm, seed, N, set)."""
    cache = v2.V2_DIR / "cache"
    if arm == "no_gate":
        p = rpe.CACHE_DIR / f"hyps_b0_{set_name}_n{k}__v2.json"
        return p if p.exists() else None
    if arm.startswith("jepa_utt_gate_recal_"):
        variant = arm.replace("jepa_utt_gate_recal_", "")
        p = P4_CACHE / f"hyps_p4recal_{variant}_s{seed}_n{n}_{set_name}.json"
        return p if p.exists() else None
    p = cache / f"hyps_{arm}_s{seed}_n{n}__v2_{set_name}_a{v2.ALPHA_GATE_DEFAULT}.json"
    return p if p.exists() else None


def _build_samples(ctx: dict, seed: int, n: int, k_pos: int,
                   k_anti: int) -> tuple[list[Sample], list[Sample]]:
    """Build harness Samples (pos + anti) with per-item bias lists."""
    bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n, ctx)
    pos_items = ctx["pos_items"]
    pos_samples = [
        Sample(
            audio_id=f"pos:{i}",
            audio=ctx["pos_waves"][i],
            reference=ctx["pos_refs"][i],
            occurrences=[(pos_items[i]["word"], pos_items[i]["pos_span_s"][0],
                          pos_items[i]["pos_span_s"][1])]
            if pos_items[i].get("word") else [],
            is_anti_context=False,
            bias_words=bias_pos[i],
        )
        for i in range(k_pos)
    ]
    anti_samples = [
        Sample(
            audio_id=f"anti:{i}",
            audio=ctx["anti_waves"][i],
            reference=ctx["anti_refs"][i],
            occurrences=[],
            is_anti_context=True,
            bias_words=bias_anti[i],
        )
        for i in range(k_anti)
    ]
    return pos_samples, anti_samples


# ---------------------------------------------------------------------------
# stage: protocol (S5.1)
# ---------------------------------------------------------------------------

def stage_protocol(args: argparse.Namespace) -> int:
    """Unified cbias-style protocol over cached real decodes (CPU only)."""
    _ensure()
    ctx = v2.build_ctx(argparse.Namespace(tag=args.tag, limit_pos=None,
                                          limit_anti=None, checkpoint_dir=None),
                       need_model=False, need_asr=False)
    config = ProtocolConfig.from_yaml(REPO / "configs" / "eval_protocol.yaml")
    results: dict = {"meta": {"tag": args.tag, "alpha_gate": v2.ALPHA_GATE_DEFAULT,
                              "seeds": list(v2.SEEDS_DEFAULT),
                              "hypothesis_source": "cached v2/phase-4 decode "
                              "artifacts (frozen whisper-large-v3, greedy)",
                              "gpu_snapshot": gpu_snapshot()},
                     "rows": []}
    missing: list[str] = []
    for n in v2.N_SWEEP_DEFAULT:
        k_pos, k_anti = v2.subset_for(n, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
        arms = list(UNIFIED_ARMS)
        if n == 1000:
            arms += list(RECAL_ARMS_N1000)
        for arm in arms:
            per_seed: dict[str, dict] = {}
            for seed in v2.SEEDS_DEFAULT:
                pos_samples, anti_samples = _build_samples(ctx, seed, n, k_pos, k_anti)
                hyps: dict[str, list] = {}
                ok = True
                for set_name, samples in (("pos", pos_samples), ("anti", anti_samples)):
                    path = _cached_hyps_path(arm, seed, n, set_name,
                                             k_pos if set_name == "pos" else k_anti)
                    if path is None:
                        ok = False
                        break
                    hyps[set_name] = v2.load_json(path)
                if not ok:
                    missing.append(f"{arm}/s{seed}/n{n}")
                    continue
                by_id = {f"pos:{i}": h for i, h in enumerate(hyps["pos"])}
                by_id.update({f"anti:{i}": h for i, h in enumerate(hyps["anti"])})

                def _runner(sample: Sample, _bw: list, _sd: int) -> list:
                    return by_id[sample.audio_id]

                seed_results = {}
                for set_name, samples in (("pos", pos_samples), ("anti", anti_samples)):
                    out = run_protocol(
                        None, samples, ["<per-item>"], [],
                        ProtocolConfig(metrics=config.metrics,
                                       distractor_sweep_n=[n], seeds=[seed]),
                        sample_runner=_runner,
                    )
                    seed_results[set_name] = out[str(n)]
                per_seed[str(seed)] = seed_results
            if not per_seed:
                continue
            row: dict = {"n_bias": n, "arm": arm, "n_seeds": len(per_seed)}
            metric_keys = ("wer", "b_wer", "u_wer", "anti_context",
                           "occurrence_ker", "hotword_recall", "hotword_f1")
            for mk in metric_keys:
                pos_vals = [s["pos"][mk] for s in per_seed.values() if mk in s["pos"]]
                anti_vals = [s["anti"][mk] for s in per_seed.values() if mk in s["anti"]]
                if pos_vals:
                    row[f"{mk}_pos_mean"] = round(float(np.mean(pos_vals)), 4)
                    if len(pos_vals) > 1:
                        row[f"{mk}_pos_std"] = round(float(np.std(pos_vals)), 4)
                if anti_vals and mk == "anti_context":
                    row["anti_context_mean"] = round(float(np.mean(anti_vals)), 4)
                if anti_vals and mk == "wer":
                    row["wer_anti_mean"] = round(float(np.mean(anti_vals)), 4)
            results["rows"].append(row)
            log(f"protocol n={n} arm={arm}: recall={row.get('hotword_recall_pos_mean')} "
                f"anti_fa={row.get('anti_context_mean')}")
    results["meta"]["missing_cells"] = missing
    _save(WS5_DIR / "ws5_unified_protocol.json", results)
    _write_protocol_csv(results)
    log(f"protocol stage -> {WS5_DIR/'ws5_unified_protocol.json'} "
        f"({len(results['rows'])} rows, {len(missing)} missing)")
    return 0


def _write_protocol_csv(results: dict) -> None:
    if not results["rows"]:
        return
    fieldnames = sorted({k for r in results["rows"] for k in r})
    path = WS5_DIR / "ws5_unified_protocol.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results["rows"])


# ---------------------------------------------------------------------------
# stage: conditions (S5.1 ledger)
# ---------------------------------------------------------------------------

def stage_conditions(args: argparse.Namespace) -> int:
    """Machine-checked condition alignment of the v2 protocol (honest)."""
    _ensure()
    profiles = load_profiles(REPO / "configs" / "experiment_conditions.yaml")
    # The v2.0 e2e protocol as actually run (wave-1/2 + phase-4).
    run = RunSpec(
        profile_id="cbias_unified",
        dataset="librispeech_rare5k",
        split="test-clean",
        base_model="whisper-large-v3",
        metrics=("wer", "b_wer", "u_wer", "anti_context", "occurrence_ker",
                 "hotword_recall", "hotword_f1", "fpr_at_95tpr", "roc_auc", "ece"),
        decoding_modes=("greedy",),   # beam NOT run -- honest violation
        distractor_ns=(0, 100, 500, 1000),  # pool caps at 1500 words
        seeds=len(v2.SEEDS_DEFAULT),
        anti_context=True,
        vocab_protocol=(
            "rare5k (EN, LibriSpeech train-frequency-derived)"
        ),
    )
    alignment = {pid: check_alignment(run, p) for pid, p in profiles.items()}
    notes = {
        "beam_mode": "beam decoding not run in v2.0 (greedy only); declared "
                     "violation vs profiles requiring [greedy, beam] -- pending M1",
        "distractor_sweep": "cbias profile requires N up to 5000; the v2 vocab "
                            "pool is 1500 words (500 core + 1000 distractors), "
                            "so N in {2000, 5000} is infeasible without vocab "
                            "expansion -- honest scope note, not a silent swap",
        "dataset": "eval sets are self-built insertions on LibriSpeech "
                   "test-clean background segments with the rare5k-derived "
                   "vocab blocks; the profile's test-other split is not used "
                   "in v2.0",
        "vocab_protocol": "the v2.0 runs use the rare5k-lineage EN block only "
                           "(no earnings entity list); the profile string also "
                           "covers earnings22, so strict string equality fails "
                           "-- declared partial coverage, recorded here rather "
                           "than papered over",
    }
    out = {"run_spec": run.__dict__, "alignment": alignment, "notes": notes,
           "gpu_snapshot": gpu_snapshot()}
    _save(WS5_DIR / "ws5_conditions_alignment.json", out)
    for pid, viol in alignment.items():
        log(f"conditions {pid}: {len(viol)} violation(s)")
    log(f"conditions stage -> {WS5_DIR/'ws5_conditions_alignment.json'}")
    return 0


# ---------------------------------------------------------------------------
# stage: rtf (S5.2, GPU)
# ---------------------------------------------------------------------------

def stage_rtf(args: argparse.Namespace) -> int:
    """Time gated vs plain decodes + scoring latency probe on GPU1."""
    _ensure()
    gpu_wait()
    ctx = v2.build_ctx(argparse.Namespace(tag=args.tag, limit_pos=None,
                                          limit_anti=None, checkpoint_dir=None),
                       need_model=True, need_asr=True)
    out: dict = {"meta": {"seed": RTF_SEED, "n_small": RTF_N_SMALL,
                          "n_large": RTF_N_LARGE, "alpha_gate": v2.ALPHA_GATE_DEFAULT,
                          "batch_size": 8, "device": ctx["gpu_name"],
                          "gpu_snapshot_start": gpu_snapshot()}}
    asr = ctx["asr"]

    def _audio_s(waves: list) -> float:
        return sum(float(np.asarray(w).size) for w in waves) / 16000.0

    def _timed(waves: list, lists: list | None, alpha: float) -> dict:
        t0 = time.time()
        asr.transcribe(waves, lists, alpha_gate=alpha, batch_size=8)
        wall = time.time() - t0
        audio = _audio_s(waves)
        return {"n_items": len(waves), "wall_s": round(wall, 2),
                "audio_s": round(audio, 2),
                "rtf": round(wall / max(audio, 1e-9), 4)}

    # warmup (model already loaded; one short pass to stabilize clocks)
    _timed(ctx["pos_waves"][:4], None, 0.0)

    thr = v2.compute_gate_thresholds(args.tag, deploy_fpr=v2.DEPLOY_FPR,
                                     ns=(100, 1000))
    t_utt100 = float(thr["utt"][("jepa", 100)])
    # N=1000: the strict 1% threshold is the known inert operating point
    # (Ablation A); time the gated pass under the recalibrated rank-1%
    # threshold so injection actually fires, and record both.
    t_utt1000_strict = float(thr["utt"][("jepa", 1000)])
    recal_p = P4_CACHE.parent / "recal_thresholds.json"
    t_utt1000 = t_utt1000_strict
    if recal_p.exists():
        try:
            t_utt1000 = float(
                v2.load_json(recal_p)["variants"]["rank1pct"]["threshold"])
        except Exception:
            pass
    out["meta"]["utt_thresholds"] = {"n100": t_utt100,
                                     "n1000_strict": t_utt1000_strict,
                                     "n1000_used_for_gated": t_utt1000}

    for n, n_items, t_utt in ((100, RTF_N_SMALL, t_utt100),
                              (1000, RTF_N_LARGE, t_utt1000)):
        waves = ctx["pos_waves"][:n_items]
        bias, _anti, _nm = v2.bias_lists_for(RTF_SEED, n, ctx)
        bias = bias[:n_items]
        disc, _car = v2.get_e2e_scores(RTF_SEED, n, "pos", ctx)
        stat = v2._utt_rows(disc)[:n_items]
        inj = [list(bl) if (np.isfinite(u) and u >= t_utt) else []
               for bl, u in zip(bias, stat)]
        out[f"n{n}"] = {
            "n_items": n_items,
            "gate_fired": int(sum(1 for l in inj if l)),
            "no_gate": _timed(waves, None, 0.0),
            "always_boost": _timed(waves, bias, v2.ALPHA_GATE_DEFAULT),
            "jepa_utt_gate": _timed(waves, inj, v2.ALPHA_GATE_DEFAULT),
        }
        log(f"rtf N={n}: no_gate={out[f'n{n}']['no_gate']['rtf']} "
            f"boost={out[f'n{n}']['always_boost']['rtf']} "
            f"gated={out[f'n{n}']['jepa_utt_gate']['rtf']}")

    # disc-head scoring-latency probe (the gate's own compute cost)
    probe: dict = {}
    for n, k in ((100, SCORING_PROBE_ITEMS), (1000, 2)):
        waves = ctx["pos_waves"][:k]
        bias, _a, nm = v2.bias_lists_for(RTF_SEED, n, ctx)
        t0 = time.time()
        rpe.score_words_sliding(ctx["model"], waves, bias[:k], nm,
                                ctx["frontend"], ctx["phoneme_vocab"],
                                ctx["char_vocab"], ctx["g2p"],
                                seed_base=RTF_SEED + 31)
        wall = time.time() - t0
        probe[f"n{n}"] = {"items": k, "wall_s": round(wall, 2),
                          "per_item_s": round(wall / k, 3)}
        log(f"rtf scoring probe N={n}: {wall/k:.2f}s/item")
    out["scoring_probe"] = probe

    # gated-pipeline RTF = (scoring + decode) / audio, per N
    for n in (100, 1000):
        dec = out[f"n{n}"]["jepa_utt_gate"]
        per_item_score = probe[f"n{n}"]["per_item_s"]
        out[f"n{n}"]["gated_pipeline_rtf"] = round(
            (dec["wall_s"] / max(dec["n_items"], 1) + per_item_score)
            / max(dec["audio_s"] / max(dec["n_items"], 1), 1e-9), 4)
    out["meta"]["gpu_snapshot_end"] = gpu_snapshot()
    _save(WS5_DIR / "ws5_rtf.json", out)
    log(f"rtf stage -> {WS5_DIR/'ws5_rtf.json'}")
    return 0


# ---------------------------------------------------------------------------
# stage: audit (S5.2 metric implementation audit)
# ---------------------------------------------------------------------------

def stage_audit(args: argparse.Namespace) -> int:
    """Audit eval_protocol.yaml metrics against real implementations."""
    _ensure()
    import yaml
    with open(REPO / "configs" / "eval_protocol.yaml", encoding="utf-8") as f:
        proto = yaml.safe_load(f) or {}
    listed = list(proto.get("metrics") or [])
    implemented = {
        "wer": "prever_bias.eval.e2e_eval.wer (unit-tested)",
        "b_wer": "prever_bias.eval.e2e_eval.b_wer via alignment attribution",
        "u_wer": "prever_bias.eval.e2e_eval.u_wer (over-biasing guard)",
        "anti_context": "e2e_eval.anti_context_score + per-item "
                        "anti_false_accept (Zhao 2019 style)",
        "occurrence_ker": "e2e_eval.occurrence_ker (KeyASRBench-style, "
                          "count-aware; wired into evaluate_block + harness)",
        "hotword_recall": "e2e_eval.hotword_recall_f1",
        "hotword_f1": "e2e_eval.hotword_recall_f1 (F1, regression-tested)",
        "fpr_at_95tpr": "prever_bias.eval.verifier_eval.fpr_at_tpr",
        "roc_auc": "prever_bias.eval.verifier_eval.roc_auc",
        "ece": "prever_bias.eval.verifier_eval ECE (gate_metrics__v2.json)",
        "rtf": "MEASURED HERE: ws5_rtf.json (decode + gated-pipeline RTF, "
               "GPU1, this suite)",
    }
    pending = {
        "cer": "pending -- character-level metrics target the zh/other "
               "benchmark suites (WS3 bilingual scope), not the EN v2.0 "
               "table; no EN implementation claimed",
        "b_cer": "pending -- same scope note as cer",
        "phrase_wer": "pending -- phrase-level bias lists belong to the "
                      "dyn-vocab benchmark track (not v2.0 single-word "
                      "hotword protocol)",
        "mer": "pending -- code-switch metric (LLM-HB profile), zh scope",
        "b_mer": "pending -- code-switch metric, zh scope",
    }
    audit = {"listed_metrics": listed,
             "implemented": {m: implemented[m] for m in listed if m in implemented},
             "measured_in_ws5": ["rtf"],
             "pending_with_reason": {m: pending[m] for m in listed if m in pending},
             "unknown": [m for m in listed if m not in implemented and m not in pending],
             "gpu_snapshot": gpu_snapshot()}
    _save(WS5_DIR / "ws5_metrics_audit.json", audit)
    log(f"audit stage -> {WS5_DIR/'ws5_metrics_audit.json'} "
        f"(implemented={len(audit['implemented'])}, pending={len(audit['pending_with_reason'])})")
    return 0


# ---------------------------------------------------------------------------
# stage: analyze
# ---------------------------------------------------------------------------

def stage_analyze(args: argparse.Namespace) -> int:
    _ensure()
    lines = ["# WS5 full evaluation suite -- summary (real runs)", ""]
    proto_p = WS5_DIR / "ws5_unified_protocol.json"
    if proto_p.exists():
        proto = v2.load_json(proto_p)
        lines += ["## S5.1 cbias-style unified protocol (cached real decodes)", "",
                  "| N | arm | recall | anti_fa | b_wer | u_wer | KER |",
                  "|---|---|---|---|---|---|---|"]
        for r in proto["rows"]:
            lines.append(
                f"| {r['n_bias']} | {r['arm']} | {r.get('hotword_recall_pos_mean')} "
                f"| {r.get('anti_context_mean')} | {r.get('b_wer_pos_mean')} "
                f"| {r.get('u_wer_pos_mean')} | {r.get('occurrence_ker_pos_mean')} |")
        if proto["meta"]["missing_cells"]:
            lines += ["", f"Missing cells (honest): {proto['meta']['missing_cells']}"]
        lines.append("")
    cond_p = WS5_DIR / "ws5_conditions_alignment.json"
    if cond_p.exists():
        cond = v2.load_json(cond_p)
        lines += ["## S5.1 condition alignment (machine-checked, honest)", ""]
        for pid, viol in cond["alignment"].items():
            lines.append(f"- **{pid}**: {len(viol)} violation(s)"
                         + ("" if not viol else f" -- {viol[:2]}"))
        lines += ["", "Notes:"]
        for k, v in cond["notes"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    rtf_p = WS5_DIR / "ws5_rtf.json"
    if rtf_p.exists():
        rtf = v2.load_json(rtf_p)
        lines += ["## S5.2 RTF (gated decode latency, GPU1)", "",
                  "| N | items | gate fired | no-gate RTF | boost RTF | gated RTF | "
                  "gated-pipeline RTF | scoring s/item |",
                  "|---|---|---|---|---|---|---|---|"]
        for n in (100, 1000):
            if f"n{n}" in rtf:
                d = rtf[f"n{n}"]
                lines.append(
                    f"| {n} | {d['n_items']} | {d['gate_fired']} "
                    f"| {d['no_gate']['rtf']} | {d['always_boost']['rtf']} "
                    f"| {d['jepa_utt_gate']['rtf']} | {d['gated_pipeline_rtf']} "
                    f"| {rtf['scoring_probe'][f'n{n}']['per_item_s']} |")
        lines.append("")
    audit_p = WS5_DIR / "ws5_metrics_audit.json"
    if audit_p.exists():
        audit = v2.load_json(audit_p)
        lines += ["## S5.2 metric audit", "",
                  f"- implemented: {sorted(audit['implemented'])}",
                  f"- measured in this suite: {audit['measured_in_ws5']}",
                  f"- pending (with reasons): {sorted(audit['pending_with_reason'])}"]
        if audit["unknown"]:
            lines.append(f"- UNKNOWN (investigate): {audit['unknown']}")
        lines.append("")
    (WS5_DIR / "ws5_summary.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"analyze stage -> {WS5_DIR/'ws5_summary.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="analyze",
                        choices=["protocol", "conditions", "rtf", "audit",
                                 "analyze", "chain"])
    parser.add_argument("--tag", default="v2")
    args = parser.parse_args()
    stages = {"protocol": stage_protocol, "conditions": stage_conditions,
              "rtf": stage_rtf, "audit": stage_audit, "analyze": stage_analyze}
    if args.stage == "chain":
        rc = 0
        for name in ("protocol", "conditions", "audit", "rtf", "analyze"):
            log(f"=== ws5 chain stage {name} ===")
            rc |= stages[name](args)
            if rc:
                break
        return rc
    return stages[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())