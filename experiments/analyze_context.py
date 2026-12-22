"""Analyze context-disambiguation experiment results (tables, CIs, summary).

Reads ``outputs/experiments/context_e2e/`` artifacts (context_e2e_results
.json, nearmiss_results.json, context_cal_summary.json) and writes:

- ``context_analysis.json``   machine-readable analysis (tables + CIs +
                              pre-registered criterion checks)
- ``context_summary.md``      human-readable summary for the parent's
                              tables/figures (matplotlib-ready numbers)

Contrasts use paired item-level bootstrap (2000 resamples, percentile 95%
CI, items pooled across seeds) -- same discipline as analyze_pivot.py.

Usage:
    python experiments/analyze_context.py [--tag s3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import OUT_DIR, log

CTX_DIR = OUT_DIR / "context_e2e"
METRIC_ORDER = (
    "hotword_recall", "hotword_f1", "b_wer", "u_wer", "pos_background_wer",
    "anti_false_accept", "overall_wer", "gate_tpr_true", "gate_fpr_cand_pos",
    "gate_fpr_cand_anti",
)
NM_METRICS = (
    "spoken_recall", "leak_query", "b_wer", "u_wer", "overall_wer",
    "inject_disambig_accuracy", "inject_no_leak", "inject_mean_count",
    "utt_detect_rate",
)
BASELINE_METHODS = (
    "b0_no_bias", "b1_always_boost", "b2_car_gate", "b3_modea_gate",
    "b3u_modea_utt", "b4_gate_lm", "b5_utt_lm",
)
CTX_METHODS = (
    "b6_ctx_topk", "b7_ctx_thresh", "b8_pstopk", "b9_lmtopk", "b10_randtopk",
    "b11_ctx_compare", "b12_ctx_cmpnm", "b13_ctx_both",
)
COMPARISON_ABLATION_FAMILIES = {
    "(a) independent scoring only": ["b7_ctx_thresh"],
    "(b) comparison / counterfactual": ["b11_ctx_compare", "b12_ctx_cmpnm"],
    "(c) both (independent + counterfactual)": ["b13_ctx_both"],
}
VARIANT_METHODS = (
    "b6_ctx_topk5", "b6_ctx_topk20", "b6_ctx_w_psim70", "b6_ctx_w_lm70",
    "b9_lmtopk_w2", "b9_lmtopk_w5",
)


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
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (round(diff, 4), round(float(lo), 4), round(float(hi), 4))


def pooled_per_item(results: dict, method: str, n_bias: str, metric: str) -> list[float]:
    """Pool per-item metric values for one method/N across seeds.

    Args:
        results: Parsed context_e2e_results dict.
        method: Method label.
        n_bias: N block key (string).
        metric: Metric key present in each block's ``per_item``.

    Returns:
        Pooled per-item value list (empty when unavailable).
    """
    out: list[float] = []
    for seed_s, n_block in results.get("seeds", {}).items():
        blk = n_block.get(n_bias, {}).get(method)
        if blk and metric in blk.get("per_item", {}):
            out.extend(blk["per_item"][metric])
    return out


def main_table(results: dict, n_bias: str, seeds: list[str]) -> dict:
    """Method x metric mean+-std across seeds for one N block.

    Args:
        results: Parsed results dict.
        n_bias: N block key (string).
        seeds: Seed keys to aggregate over.

    Returns:
        Dict method -> metric -> {"mean", "std", "n_seeds", "source"}.
    """
    table: dict = {}
    for seed_s in seeds:
        n_block = results.get("seeds", {}).get(seed_s, {})
        for method, blk in n_block.get(n_bias, {}).items():
            src = blk.get("source", "")
            alias = blk.get("alias_of", "")
            table.setdefault(method, {"source": src, "alias_of": alias})
            for k in METRIC_ORDER:
                if k in blk:
                    table[method].setdefault("_vals", {}).setdefault(k, []).append(float(blk[k]))
    out: dict = {}
    for method, d in table.items():
        out[method] = {
            "source": d["source"], "alias_of": d.get("alias_of", ""),
            **{
                k: {"mean": round(float(np.mean(v)), 4),
                    "std": round(float(np.std(v)), 4), "n_seeds": len(v)}
                for k, v in d["_vals"].items()
            },
        }
    return out


def nm_table(nm_results: dict, cond: str, seeds: list[str]) -> dict:
    """Method x metric mean+-std across seeds for one NM condition.

    Args:
        nm_results: Parsed nearmiss_results dict.
        cond: ``A1`` or ``A2``.
        seeds: Seed keys (strings).

    Returns:
        Dict method -> metric -> {"mean", "std", "n_seeds"}.
    """
    table: dict = {}
    for seed_s in seeds:
        for method, blk in nm_results.get(cond, {}).get(seed_s, {}).items():
            table.setdefault(method, {})
            for k in NM_METRICS:
                if k in blk:
                    table[method].setdefault(k, []).append(float(blk[k]))
    return {
        m: {k: {"mean": round(float(np.mean(v)), 4),
                "std": round(float(np.std(v)), 4), "n_seeds": len(v)}
            for k, v in metrics.items()}
        for m, metrics in table.items()
    }


LITERATURE_TABLE = [
    {"method": "BR-ASR (Interspeech 2025)", "protocol": "QwenAudio SpeechLLM + contrastive bias retrieval; LibriSpeech natural occurrences; N<=200k",
     "numbers": "B-WER 2.8%/7.1% (N=2000, -45% rel.); baseline 8.4%/18.4%",
     "comparability": "Different base model (fine-tuned SpeechLLM vs frozen Whisper), natural-occurrence vs TTS-insertion protocol -- NOT directly comparable"},
    {"method": "AFG-Bias (Interspeech 2026)", "protocol": "Frozen LLM-ASR (FireRedASR) + CAR retrieval + gated fusion; Chinese AISHELL-family",
     "numbers": "Finance CER 6.04->2.96 (-51.0% rel.); OSUM 10.93->2.83 (-74.1%); gating-ablation -> CER 20.18 (hallucination)",
     "comparability": "Different language/dataset/base model/metric (CER) -- NOT directly comparable"},
    {"method": "PARCO (arXiv 2509.04357)", "protocol": "Phoneme-aware encoding + CED + entity supervision; AISHELL-1/DATA2",
     "numbers": "AISHELL-1 CER 4.22%; DATA2 WER 11.14% (1000 distractors)",
     "comparability": "Different dataset/base model/protocol -- NOT directly comparable"},
    {"method": "EHRA (RoCLING 2026)", "protocol": "Frozen Qwen3-ASR + two-stage hotword retrieval/filter; AISHELL (Chinese)",
     "numbers": "(qualitative: retrieval+filtering family; specific numbers not verified from the paper)",
     "comparability": "Different language/dataset -- NOT directly comparable"},
]


def check_criteria(analysis: dict) -> dict:
    """Evaluate the pre-registered success criteria (docs/CONTEXT_DISAMBIQ_PLAN.md §3).

    Args:
        analysis: Analysis dict with ``main_tables`` / ``nm_tables`` /
            ``nm_b`` / ``calibration``.

    Returns:
        Dict criterion -> {"status", "detail"}.
    """
    checks: dict = {}
    mt = analysis.get("main_tables", {}).get("100", {})
    b3u = mt.get("b3u_modea_utt", {})

    def _m(method: str, metric: str) -> float | None:
        return mt.get(method, {}).get(metric, {}).get("mean")

    # S1: context-filtered recall >= 0.25 AND u_wer <= 0.45
    s1_hits = []
    for m in ("b6_ctx_topk", "b7_ctx_thresh", "b8_pstopk"):
        rec, u = _m(m, "hotword_recall"), _m(m, "u_wer")
        if rec is not None and u is not None and rec >= 0.25 and u <= 0.45:
            s1_hits.append(m)
    checks["S1_e2e_tradeoff"] = {
        "status": "PASS" if s1_hits else "FAIL",
        "detail": f"methods meeting recall>=0.25 & u_wer<=0.45: {s1_hits or 'none'} "
                  f"(b3u recall={_m('b3u_modea_utt','hotword_recall')}, u_wer={_m('b3u_modea_utt','u_wer')})",
    }
    # S2: NM-A2 disambiguation accuracy > 0.5
    a2 = analysis.get("nm_tables", {}).get("A2", {})
    best_disamb = max(
        ((m, d.get("inject_disambig_accuracy", {}).get("mean", 0.0))
         for m, d in a2.items() if "inject_disambig_accuracy" in d),
        key=lambda x: x[1], default=(None, 0.0),
    )
    checks["S2_nm_a2_disambiguation"] = {
        "status": "PASS" if best_disamb[1] > 0.5 else "FAIL",
        "detail": f"best injection-level disambiguation: {best_disamb}",
    }
    # S3: NM-B cloze ranking > 0.65 AND > psim
    nb = analysis.get("nm_b", {}).get("ranking_accuracy", {})
    c_lo, c_ps = nb.get("cloze", {}).get("mean"), nb.get("psim", {}).get("mean")
    c_pair = nb.get("cloze_pairwise", {}).get("mean")
    checks["S3_nm_b_language_disambiguation"] = {
        "status": "PASS" if (c_lo is not None and c_ps is not None and c_lo > 0.65 and c_lo > c_ps) else "FAIL",
        "detail": f"cloze top-1={c_lo} pairwise={c_pair} psim top-1={c_ps} random={nb.get('random', {}).get('mean')}",
    }
    # S4: LM-only selection ~ chance in protocol (b9 vs b10 random control)
    b9, b10 = _m("b9_lmtopk", "hotword_recall"), _m("b10_randtopk", "hotword_recall")
    checks["S4_lm_only_chance_boundary"] = {
        "status": "INFO",
        "detail": f"b9_lmtopk recall={b9} vs random control b10={b10} (pilot AUC cloze="
                  f"{analysis.get('calibration', {}).get('auc', {}).get('cloze')})",
    }
    # S5: comparison-based (Mode B structure in the linguistic domain) vs
    # independent scoring -- user directive 2026-12-22
    a2 = analysis.get("nm_tables", {}).get("A2", {})

    def _disamb(method: str) -> float | None:
        d = a2.get(method, {}).get("inject_disambig_accuracy", {})
        return d.get("mean")

    indep = _disamb("nm_fused_thresh") or _disamb("b7_ctx_thresh")
    cmp_best = max(
        (_disamb(m) for m in ("nm_b11_compare", "nm_b12_cmpnm", "nm_b13_both")
         if _disamb(m) is not None),
        default=None,
    )
    pw = analysis.get("nm_pairwise", {})
    checks["S5_comparison_vs_independent"] = {
        "status": ("PASS" if (cmp_best is not None and indep is not None
                              and cmp_best > indep) else
                   ("INFO" if cmp_best is None or indep is None else "FAIL")),
        "detail": (f"NM-A2 injection disambiguation: independent={indep} "
                   f"comparison-best={cmp_best}; pairwise spoken-winner "
                   f"(cloze/psim/fused)={pw.get('A2', {})}"),
    }
    return checks


def render_md(analysis: dict) -> str:
    """Render the human-readable summary markdown.

    Args:
        analysis: Full analysis dict.

    Returns:
        Markdown string.
    """
    lines: list[str] = []
    lines.append("# Context Disambiguation — experiment summary")
    lines.append("")
    lines.append("Auto-generated by `experiments/analyze_context.py`. "
                 "Pre-registered plan: `docs/CONTEXT_DISAMBIQ_PLAN.md`.")
    lines.append("")
    cal = analysis.get("calibration", {})
    lines.append("## Calibration (pivot_cal, gate words — disjoint from e2e)")
    lines.append("")
    lines.append(f"- candidate AUC: cloze={cal.get('auc', {}).get('cloze')} "
                 f"psim={cal.get('auc', {}).get('psim')} lex={cal.get('auc', {}).get('lex')} "
                 f"fused={cal.get('auc', {}).get('fused')} (n={cal.get('n_candidates')})")
    th = cal.get("theta", {}).get("0.05", {})
    lines.append(f"- theta_fused @ candidate FPR<=5%: {th.get('theta_fused')} "
                 f"(cal TPR={th.get('tpr')}, FPR={th.get('fpr')})")
    lines.append("")
    for n_bias in ("0", "100"):
        mt = analysis.get("main_tables", {}).get(n_bias, {})
        if not mt:
            continue
        lines.append(f"## Main table (N={n_bias}, 3-seed mean±std)")
        lines.append("")
        header = "| method | source | " + " | ".join(m.replace("_", " ") for m in METRIC_ORDER[:7]) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(METRIC_ORDER[:7]) + 2))
        order = [m for m in BASELINE_METHODS + CTX_METHODS if m in mt]
        order += [m for m in mt if m not in order]
        for m in order:
            d = mt[m]
            cells = []
            for met in METRIC_ORDER[:7]:
                v = d.get(met)
                cells.append(f"{v['mean']:.3f}±{v['std']:.3f}" if v else "--")
            src = d.get("source", "") + (f" (alias {d['alias_of']})" if d.get("alias_of") else "")
            lines.append(f"| {m} | {src} | " + " | ".join(cells) + " |")
        lines.append("")
    ci = analysis.get("contrasts", {})
    if ci:
        lines.append("## Paired bootstrap CIs (context vs gate-only / phonesim-hybrid, N=100)")
        lines.append("")
        lines.append("| contrast | metric | Δ mean | 95% CI |")
        lines.append("|---|---|---|---|")
        for key, d in ci.items():
            lines.append(f"| {key} | {d['metric']} | {d['diff']} | [{d['ci_lo']}, {d['ci_hi']}] |")
        lines.append("")
    for cond in ("A1", "A2"):
        t = analysis.get("nm_tables", {}).get(cond, {})
        if not t:
            continue
        lines.append(f"## Near-miss {cond} (3-seed mean±std)")
        lines.append("")
        lines.append("| method | spoken recall | leak query | b_wer | u_wer | inject disambig | inject no-leak | utt detect |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for m, d in t.items():
            def g(k):
                v = d.get(k)
                return f"{v['mean']:.3f}±{v['std']:.3f}" if v else "--"
            lines.append(f"| {m} | {g('spoken_recall')} | {g('leak_query')} | {g('b_wer')} | "
                         f"{g('u_wer')} | {g('inject_disambig_accuracy')} | {g('inject_no_leak')} | {g('utt_detect_rate')} |")
        lines.append("")
        pw = analysis.get("nm_pairwise", {}).get(cond, {})
        if pw:
            lines.append(f"### NM-{cond} pairwise counterfactual comparison (spoken w′ vs query w)")
            lines.append("")
            lines.append("Accuracy of the linguistic comparison picking the SPOKEN member "
                         "(chance = 0.5; Mode B's structure in the linguistic domain):")
            lines.append("")
            lines.append("| seed | cloze | psim | fused |")
            lines.append("|---|---|---|---|")
            for seed_s in sorted(pw):
                d = pw[seed_s]
                lines.append(f"| {seed_s} | {d.get('cloze', 0):.3f} | {d.get('psim', 0):.3f} | {d.get('fused', 0):.3f} |")
            lines.append("")
    nb = analysis.get("nm_b", {})
    if nb:
        lines.append("## NM-B (semantically-informative controlled probe)")
        lines.append("")
        ra = nb.get("ranking_accuracy", {})
        lines.append("| scorer | top-1 acc | pairwise (spoken>alt) |")
        lines.append("|---|---|---|")
        for comp in ("cloze", "psim", "lex", "random", "fused"):
            v = ra.get(comp, {}).get("mean")
            p = ra.get(f"{comp}_pairwise", {}).get("mean")
            lines.append(f"| {comp} | {v:.3f} | {p if p is not None else '--'} |" if v is not None
                         else f"| {comp} | -- | -- |")
        lines.append("")
        lines.append(f"n_items={nb.get('n_items')} — controlled synthetic probe "
                     "(template contexts + clean TTS); NOT a protocol benchmark number.")
        demo = nb.get("injection_demo", {})
        if demo:
            lines.append("")
            lines.append("Injection demo (spoken-member output rate): "
                         + ", ".join(f"{m}={d['spoken_output_rate']:.3f}" for m, d in demo.items()))
        lines.append("")
    ab = analysis.get("ablations", {})
    if ab:
        lines.append("## Ablations (seed 20261221, N=100)")
        lines.append("")
        lines.append("| variant | recall | f1 | b_wer | u_wer | anti_fa | overall |")
        lines.append("|---|---|---|---|---|---|---|")
        for m, d in ab.items():
            cells = []
            for met in ("hotword_recall", "hotword_f1", "b_wer", "u_wer",
                        "anti_false_accept", "overall_wer"):
                v = d.get(met)
                cells.append(f"{v:.3f}" if isinstance(v, (int, float)) else "--")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("### Comparison-based disambiguation families (user directive 2026-12-22)")
        lines.append("")
        lines.append("Mode B's counterfactual STRUCTURE (relative comparison, not absolute "
                     "scores) moved from the acoustic domain (RC1-dead) to the linguistic "
                     "domain. Family mapping: (a) independent = b7_ctx_thresh; "
                     "(b) comparison/counterfactual = b11_ctx_compare (band winner-take-all "
                     "by linguistic fit) + b12_ctx_cmpnm (ctx(w) vs ctx(twin(w))); "
                     "(c) both = b13_ctx_both. NM analogues: nm_b11_compare / nm_b12_cmpnm / "
                     "nm_b13_both (NM tables above).")
        lines.append("")
    checks = analysis.get("criteria_checks", {})
    if checks:
        lines.append("## Pre-registered criteria (docs/CONTEXT_DISAMBIQ_PLAN.md §3)")
        lines.append("")
        for k, v in checks.items():
            lines.append(f"- **{k}**: {v['status']} — {v['detail']}")
        lines.append("")
    lines.append("## SOTA literature context (SEPARATE table — NOT directly comparable)")
    lines.append("")
    lines.append("| method | protocol | reported numbers | comparability caveat |")
    lines.append("|---|---|---|---|")
    for row in LITERATURE_TABLE:
        lines.append(f"| {row['method']} | {row['protocol']} | {row['numbers']} | {row['comparability']} |")
    lines.append("")
    lines.append("## Honest boundaries")
    lines.append("")
    lines.append("- Random-background insertion ⇒ background semantics carry no hotword info; "
                 "LM-cloze candidate selection is expected at chance there (pilot AUC 0.53; "
                 "phonesim trace AUC 0.64 is the usable utterance-internal signal).")
    lines.append("- NM-B is a controlled synthetic probe (templates + clean TTS): directional "
                 "evidence that language disambiguates w vs w′ when the context is informative.")
    lines.append("- The acoustic utt-gate is unchanged; all deltas are attributable to the "
                 "word-selection stage. N=0 top-k methods alias b3u (single candidate).")
    lines.append("- Baseline cells are reused read-only from `pivot_results__s3.json` "
                 "(identical protocol), not re-run.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Run the analysis and write artifacts.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="tag suffix of the results files")
    args = parser.parse_args()
    suffix = f"__{args.tag}" if args.tag else ""

    e2e_path = CTX_DIR / f"context_e2e_results{suffix}.json"
    nm_path = CTX_DIR / f"nearmiss_results{suffix}.json"
    cal_path = CTX_DIR / f"context_cal_summary{suffix}.json"
    if not e2e_path.exists():
        log(f"missing {e2e_path}")
        return 1
    results = json.loads(e2e_path.read_text(encoding="utf-8"))
    nm = json.loads(nm_path.read_text(encoding="utf-8")) if nm_path.exists() else {}
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}

    seeds = sorted(results.get("seeds", {}).keys())
    analysis: dict = {
        "meta": {"tag": args.tag, "seeds": seeds,
                 "source_results": str(e2e_path), "source_nearmiss": str(nm_path)},
        "calibration": cal,
        "main_tables": {},
        "contrasts": {},
        "nm_tables": {},
        "nm_pairwise": nm.get("pairwise", {}),
        "nm_b": nm.get("B", {}),
        "ablations": {},
        "literature_table": LITERATURE_TABLE,
    }
    n_blocks = sorted({n for s in seeds for n in results["seeds"].get(s, {})}, key=int)
    for n_bias in n_blocks:
        analysis["main_tables"][n_bias] = main_table(results, n_bias, seeds)

    # contrasts at the largest N (selection matters most there)
    if n_blocks:
        n_big = max(n_blocks, key=int)
        contrasts = (
            ("b6_ctx_topk", "b3u_modea_utt"), ("b8_pstopk", "b3u_modea_utt"),
            ("b7_ctx_thresh", "b3u_modea_utt"), ("b6_ctx_topk", "b5_utt_lm"),
            ("b8_pstopk", "b5_utt_lm"), ("b9_lmtopk", "b10_randtopk"),
            ("b6_ctx_topk", "b0_no_bias"),
        )
        for a_m, b_m in contrasts:
            for metric in ("hotword_recall", "u_wer", "overall_wer"):
                pa = pooled_per_item(results, a_m, n_big, metric)
                pb = pooled_per_item(results, b_m, n_big, metric)
                if not pa or not pb or len(pa) != len(pb):
                    continue
                d, lo, hi = bootstrap_ci_paired(pa, pb)
                key = f"{a_m} - {b_m} @N={n_big}"
                analysis["contrasts"][key] = {
                    "metric": metric, "diff": d, "ci_lo": lo, "ci_hi": hi,
                    "n_items": len(pa),
                }

    # NM tables
    nm_seeds = sorted({s for c in ("A1", "A2") for s in nm.get(c, {})})
    for cond in ("A1", "A2"):
        if nm.get(cond):
            analysis["nm_tables"][cond] = nm_table(nm, cond, nm_seeds)

    # ablations (variant methods at seed[0]/N=100)
    if seeds and n_blocks:
        n_big = max(n_blocks, key=int)
        s0 = seeds[0]
        blk_all = results["seeds"].get(s0, {}).get(n_big, {})
        for m in VARIANT_METHODS:
            if m in blk_all:
                analysis["ablations"][m] = {
                    k: blk_all[m][k] for k in METRIC_ORDER if k in blk_all[m]}

    analysis["criteria_checks"] = check_criteria(analysis)

    (CTX_DIR / f"context_analysis{suffix}.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    (CTX_DIR / f"context_summary{suffix}.md").write_text(
        render_md(analysis), encoding="utf-8")
    log(f"analysis -> {CTX_DIR / f'context_analysis{suffix}.json'}")
    log(f"summary  -> {CTX_DIR / f'context_summary{suffix}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())