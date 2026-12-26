#!/usr/bin/env python3
"""WS-B versatility table (B2.5): ONE calibrated ZH gate, N frozen
backbones -- cross-backbone evidence for the method's backbone
versatility. Separate artifact from the §F main tables: F.1b ZH stays
firered-canonical per the user's track directive (docs/
ZH_CANONICAL_BASIS.md); this table is versatility EVIDENCE, and its
whisper row is the WS3 bilingual SECONDARY decode basis (labelled).

Rows    = backbones: whisper-large-v3 (WS3 bilingual basis),
          FireRedASR-LLM-L (firered-zh-v1 canonical), OSUM
          (osum-zh-v1), Kimi-Audio-7B (kimi-zh-v1, pending).
Columns = gate quality (FPR@95%TPR / AUC / ECE) -- SHARED BY
          CONSTRUCTION (one calibrated gate: the ZH gate is calibrated
          on pivot_cal/gate splits from backbone-agnostic disc/CAR
          scores -- waveforms + text + g2p only, no ASR hypothesis;
          identical values across rows are expected, not a coincidence)
          + per-backbone e2e recall / anti-FA / precision / CER per arm
          at N in {0, 100}.

B3 honest scope (stated in the artifact): bias lists are text/g2p-based
-> the CANDIDATE sets are identical across backbones; only the injection
path differs (logits-domain boost into each backbone's LLM logit space).
Where an arm shows no gain over no_gate on a backbone, that is reported
as a boundary result, never forced.

Sources (no hand-transcribed numbers):
  gate metrics   v2_ws3_bilingual/gate_metrics__v2zh.json
  whisper row    final_v23/zh_unified_whisper__v23.json
  firered row    final_v23/zh_unified__v23.json
  osum row       osum_zh/osum_zh_summary.json (fallback: per-seed
                 osum_zh_results_s*__osumzh.json recomputed)
  kimi row       pending (parallel agent)

Usage:
    python3 scripts/build_wsb_versatility.py --artifacts-dir \
        outputs/experiments [--out-dir outputs/experiments/wsb_versatility]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

SEEDS = (20261221, 20261222, 20261223)
N_POINTS = ("0", "100")
# fragment/unify method keys (shared vocabulary across rows)
ARMS = ("no_gate", "always_boost", "car_style", "car_utt_gate",
        "jepa_utt", "jepa_word")
METRICS = ("recall", "f1", "precision", "false_accept", "cer")
# osum results use the wsb arm naming; map to the fragment vocabulary
OSUM_ARM_MAP = {"no_gate": "no_gate", "always_boost": "always_boost",
                "car_word_gate": "car_style", "car_utt_gate": "car_utt_gate",
                "jepa_utt_gate": "jepa_utt", "jepa_word_gate": "jepa_word"}

GATE_SHARED_NOTE = (
    "SHARED BY CONSTRUCTION: one calibrated ZH gate (pivot_cal/gate "
    "calibration from backbone-agnostic disc/CAR scores -- waveforms + "
    "bias lists + g2p, no ASR hypothesis); the backbone only affects "
    "decode/injection. Identical values across rows are expected, not a "
    "coincidence.")
B3_SCOPE_NOTE = (
    "B3 honest scope: bias lists are text/g2p-based -> identical "
    "candidate sets across backbones; only the injection path differs "
    "(logits-domain boost per backbone logit space). Arms with no gain "
    "over no_gate on a backbone are boundary results, reported as-is.")

BACKBONE_ROWS = (
    ("whisper-large-v3", "whisper-ws3-bilingual-v1",
     "SECONDARY decode basis (WS3 bilingual): HF generate, "
     "max_new_tokens 128, batch 8, HF-default repetition penalty, "
     "cf4e191-era gates. Same ZH gate; NOT the §F F.1b canonical basis."),
    ("FireRedASR-LLM-L", "firered-zh-v1",
     "§F F.1b CANONICAL basis (user track directive): rep3.0, batch 8 "
     "pinned, post-2026-12-26 fixes, wsb glue runner for gate arms."),
    ("OSUM", "osum-zh-v1",
     "Versatility backbone (WS-B B1.1/B2.2): frozen OSUM (Whisper-style "
     "encoder + Qwen2-7B), greedy, max_new_tokens 128, rep 1.0 knob, "
     "batch pinned in cache tags; gate protocol delegated verbatim from "
     "run_wsb_zh_firered."),
    ("Kimi-Audio-7B", "kimi-zh-v1",
     "pending (parallel agent builds the kimi runner)."),
)


def _load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ms(mean, std) -> str:
    return f"{float(mean):.4f}±{float(std):.4f}"


def _pending(what: str) -> dict:
    return {m: f"pending: {what}" for m in METRICS}


def gate_metrics(art: Path) -> dict:
    """Shared gate-quality column source (v2_ws3_bilingual gate report)."""
    p = art / "v2_ws3_bilingual" / "gate_metrics__v2zh.json"
    if not p.exists():
        return {}
    blob = _load(p)
    out = {}
    for gate, g in (blob.get("gates") or {}).items():
        if not isinstance(g, dict) or "auc" not in g:
            continue
        out[gate] = {
            "auc": g.get("auc"),
            "fpr_at_95tpr": g.get("fpr_at_95tpr"),
            "ece_iso_cv5": g.get("ece_iso_cv5"),
            "ece_platt_cv5": g.get("ece_platt_cv5"),
        }
    return out


def row_from_fragment(art: Path, frag_name: str) -> dict:
    """{arm: {n: {metric: cell-string}}} from a unify fragment."""
    p = art / "final_v23" / frag_name
    if not p.exists():
        return {}
    frag = _load(p)
    out = {}
    for method, block in (frag.get("main_table") or {}).items():
        if method not in ARMS:
            continue
        row = {}
        for n_key, n in (("zh", "100"), ("zh_n0", "0")):
            cells = block.get(n_key) or {}
            row[n] = {m: cells.get(m) for m in METRICS}
        out[method] = row
    return out


def row_from_osum(art: Path) -> dict:
    """{arm: {n: {metric: cell}}} from the osum analyze summary (or the
    per-seed results recomputed with the same mean±std convention)."""
    summary_p = art / "osum_zh" / "osum_zh_summary.json"
    if summary_p.exists():
        summary = _load(summary_p).get("summary", {})
        out: dict = {}
        for key, blk in summary.items():
            n_s, arm = key.split(":", 1)
            method = OSUM_ARM_MAP.get(arm, arm)
            if method not in ARMS or arm.endswith(tuple(
                    f"_a{a:g}" for a in (0.4, 2.0, 4.0))):
                continue  # sweep keys stay out of the primary table
            cells = {}
            for m, k in (("recall", "hotword_recall"), ("f1", "hotword_f1"),
                         ("precision", "hotword_precision"),
                         ("false_accept", "anti_false_accept"),
                         ("cer", "cer")):
                v = (blk.get(k) or {})
                cells[m] = _ms(v["mean"], v["std"]) if v.get("mean") \
                    is not None else None
            out.setdefault(method, {})[n_s] = cells
        return out
    # fallback: recompute from per-seed results
    per_seed = {}
    for seed in SEEDS:
        p = art / "osum_zh" / f"osum_zh_results_s{seed}__osumzh.json"
        if p.exists():
            per_seed[seed] = _load(p)
    if len(per_seed) != len(SEEDS):
        return {}
    out = {}
    for method_src, method in OSUM_ARM_MAP.items():
        if method not in ARMS:
            continue
        for n in N_POINTS:
            blocks = [ps.get("seed_results", {}).get(n, {}).get(method_src)
                      for ps in per_seed.values()]
            if not all(blocks):
                continue
            cells = {}
            for m, k in (("recall", "hotword_recall"),
                         ("f1", "hotword_f1"),
                         ("precision", "hotword_precision"),
                         ("false_accept", "anti_false_accept"),
                         ("cer", "cer")):
                vals = [float(b[k]) for b in blocks]
                cells[m] = _ms(statistics.fmean(vals),
                               statistics.pstdev(vals))
            out.setdefault(method, {})[n] = cells
    return out


def build(art: Path) -> dict:
    gates = gate_metrics(art)
    rows_src = {
        "whisper-large-v3": row_from_fragment(
            art, "zh_unified_whisper__v23.json"),
        "FireRedASR-LLM-L": row_from_fragment(art, "zh_unified__v23.json"),
        "OSUM": row_from_osum(art),
        "Kimi-Audio-7B": {},
    }
    backbones = {}
    for name, basis_id, note in BACKBONE_ROWS:
        arms_src = rows_src.get(name, {})
        arms = {}
        complete = True
        for arm in ARMS:
            row = {}
            for n in N_POINTS:
                cells = (arms_src.get(arm) or {}).get(n) or {}
                if cells and all(cells.get(m) for m in METRICS):
                    row[n] = {m: cells[m] for m in METRICS}
                else:
                    row[n] = _pending(f"{name} {arm} N={n} artifacts")
                    complete = False
            arms[arm] = row
        backbones[name] = {
            "basis_id": basis_id,
            "note": note,
            "status": "filled" if complete and arms_src else
                      ("partial" if arms_src else "pending"),
            "arms": arms,
        }
    return {
        "meta": {
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime()),
            "seeds": list(SEEDS),
            "n_points": list(N_POINTS),
            "gate_shared_note": GATE_SHARED_NOTE,
            "b3_scope_note": B3_SCOPE_NOTE,
            "f1b_note": ("§F F.1b ZH main table stays firered-canonical "
                         "per the user's track directive; this artifact "
                         "is versatility evidence only."),
            "sources": {
                "gate_metrics": "v2_ws3_bilingual/gate_metrics__v2zh.json",
                "whisper-large-v3": "final_v23/zh_unified_whisper__v23.json",
                "FireRedASR-LLM-L": "final_v23/zh_unified__v23.json",
                "OSUM": "osum_zh/osum_zh_summary.json",
                "Kimi-Audio-7B": "pending (parallel agent)",
            },
        },
        "gate_metrics_shared": gates,
        "backbones": backbones,
    }


def _md_table(data: dict) -> str:
    lines = ["# WS-B versatility table (B2.5) -- one gate, N backbones",
             "",
             f"_Generated {data['meta']['generated_utc']}. "
             f"Seeds {','.join(str(s) for s in data['meta']['seeds'])}; "
             f"N in {', '.join(data['meta']['n_points'])}. "
             f"mean±std over 3 seeds._",
             "",
             "## Gate quality (SHARED by construction)",
             "",
             data["meta"]["gate_shared_note"],
             ""]
    g = data.get("gate_metrics_shared") or {}
    if g:
        lines += ["| gate | FPR@95%TPR | AUC | ECE (iso cv5) | ECE (platt cv5) |",
                  "|---|---|---|---|---|"]
        for gate, vals in sorted(g.items()):
            lines.append(
                f"| {gate} | {vals.get('fpr_at_95tpr')} | "
                f"{vals.get('auc')} | {vals.get('ece_iso_cv5')} | "
                f"{vals.get('ece_platt_cv5')} |")
    else:
        lines.append("_(gate_metrics__v2zh.json absent)_")
    lines += ["", "## Primary operating point: jepa_utt @ N=100", "",
              "| backbone (basis) | status | recall | anti-FA | precision | CER |",
              "|---|---|---|---|---|---|"]
    for name, basis_id, _note in BACKBONE_ROWS:
        bb = data["backbones"][name]
        cells = bb["arms"]["jepa_utt"]["100"]
        lines.append(
            f"| {name} ({basis_id}) | {bb['status']} | "
            f"{cells.get('recall')} | {cells.get('false_accept')} | "
            f"{cells.get('precision')} | {cells.get('cer')} |")
    lines += ["", "## Extended: all arms x N (recall / anti-FA / "
              "precision / CER)", ""]
    for name, basis_id, note in BACKBONE_ROWS:
        bb = data["backbones"][name]
        lines += [f"### {name} — {basis_id} ({bb['status']})", "",
                  f"_{note}_", "",
                  "| N | arm | recall | anti-FA | precision | CER |",
                  "|---|---|---|---|---|---|"]
        for arm in ARMS:
            for n in N_POINTS:
                c = bb["arms"][arm][n]
                lines.append(
                    f"| {n} | {arm} | {c.get('recall')} | "
                    f"{c.get('false_accept')} | {c.get('precision')} | "
                    f"{c.get('cer')} |")
        lines.append("")
    lines += ["---", "", data["meta"]["b3_scope_note"], "",
              data["meta"]["f1b_note"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts-dir", type=Path,
                    default=REPO / "outputs" / "experiments")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <artifacts-dir>/wsb_versatility")
    args = ap.parse_args()
    out_dir = args.out_dir or (args.artifacts_dir / "wsb_versatility")
    data = build(args.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "versatility_table.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    md = _md_table(data)
    (out_dir / "versatility_table.md").write_text(md, encoding="utf-8")
    print(f"wrote {out_dir}/versatility_table.{{json,md}}")
    for name, _b, _n in BACKBONE_ROWS:
        bb = data["backbones"][name]
        c = bb["arms"]["jepa_utt"]["100"]
        print(f"  {name:20s} {bb['status']:8s} jepa_utt@100 recall="
              f"{str(c.get('recall'))[:22]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())