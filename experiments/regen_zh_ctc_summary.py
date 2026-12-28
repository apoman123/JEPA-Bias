"""Regenerate ws2/zh_ctc/summary.md from current cal.json (+ e2e.json if present).

Server artifacts under outputs/ are gitignored, so the committed source of
truth for the zh CTC summary is this script: run it on the server after a
cal/e2e run and commit the regenerated doc from the output it prints.

    ~/JEPA-Bias/.venv-gpu/bin/python experiments/regen_zh_ctc_summary.py \
        [--dir outputs/experiments/ws2/zh_ctc] [--stdout]

Blank identity is UNIDENTIFIABLE from the blank-scan CER (candidates
collapse identically -- see run_ws2_zh_ctc.py); the summary therefore
reports blank_id as the resolve_blank_id <pad> convention and relies on
the control AUC / e2e gains, never on the scan.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(cal: dict, e2e: dict | None) -> str:
    m = cal["meta"]
    lines = ["# C2.4 zh CTC parity -- Chinese CTC spotter + gates", "",
             f"spotter: {m['spotter_source']}",
             f"blank={m['blank_id']} (UNIDENTIFIABLE by blank-scan CER "
             f"{m['blank_scan_cer']}: candidates collapse identically -- "
             f"blank identity is the <pad> convention from "
             f"resolve_blank_id, validated only via AUC/e2e, not the scan); "
             f"vocab {m['vocab_size']}; pool OOV {m['pool_oov_words']}/"
             f"{m['pool_size']}",
             f"sanity AUC (pooled q-vs-d) "
             f"{m['sanity_auc_pooled_query_vs_distractor']}"
             f"; control AUC {m['control_auc_per_item']} "
             f"(gate {m['control_gate']}: {m['control_gate_pass']})",
             f"thresholds: ctc_score >= {cal['thresholds']['ctc_score']:.4f} | "
             f"dvpa log_tau = {cal['thresholds']['dvpa_log_tau']:.4f}"]
    if e2e is None:
        lines.append("\n_e2e.json not present; e2e table omitted._")
        return "\n".join(lines) + "\n"
    lines += ["", "| N | variant | recall | F1 | anti_fa | b_cer | u_cer | "
              "overall_cer |", "|---|---|---|---|---|---|---|---|"]
    for n_s, block in e2e.get("by_n", {}).items():
        for variant, b in block.items():
            lines.append(f"| {n_s} | {variant} | {b.get('hotword_recall')} | "
                         f"{b.get('hotword_f1')} | "
                         f"{b.get('anti_false_accept')} | {b.get('b_cer')} | "
                         f"{b.get('u_cer')} | {b.get('overall_cer')} |")
    comp = e2e.get("comparison_recorded_arms", {})
    if comp:
        lines += ["", "## Recorded zh arms (same seed)",
                  "| N | arm | recall | F1 | anti_fa |",
                  "|---|---|---|---|"]
        for n_s, arms in comp.items():
            for arm, mm in arms.items():
                lines.append(f"| {n_s} | {arm} | {mm.get('hotword_recall')} | "
                             f"{mm.get('hotword_f1')} | "
                             f"{mm.get('anti_false_accept')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="outputs/experiments/ws2/zh_ctc")
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args()
    d = Path(args.dir)
    cal = json.loads((d / "cal.json").read_text(encoding="utf-8"))
    e2e = None
    if (d / "e2e.json").exists():
        e2e = json.loads((d / "e2e.json").read_text(encoding="utf-8"))
    text = render(cal, e2e)
    if args.stdout:
        print(text)
    else:
        (d / "summary.md").write_text(text, encoding="utf-8")
        print(f"wrote {d / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
