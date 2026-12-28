"""Regenerate the EN Gate-2 ``calibration`` block from the stored npz.

The stored ``verifier_p1_improved/gate2_results.json`` calibration block
was generated with stale code/npZ (audit F-3): isotonic ECE 0.0974 and
gate FPR/TPR 0.987/0.9965 do not reproduce from the stored
``gate2_scores.npz`` + current ``calibrate_and_report``. This script
recomputes the block CPU-only from the npz (no training, no GPU, no
re-scoring) and splices it into a copy of the JSON, preserving every
other section byte-for-byte semantically. Run on the server (where the
npz lives) or anywhere the npz + JSON are present:

    .venv-gpu/bin/python scripts/regen_gate2_calibration.py \
        --npz outputs/experiments/verifier_p1_improved/gate2_scores.npz \
        --json outputs/experiments/verifier_p1_improved/gate2_results.json \
        --out outputs/experiments/verifier_p1_improved/gate2_results.json

Expected (verified 2026-12-28, Wave-1 fix): iso ECE 0.0485, Platt ECE
0.0355 (unchanged), isotonic gate @0.01 threshold 0.415584 with
calibration-split achieved FPR 0.0764 / TPR 0.0912 and ``infeasible``
flagged (max-probability fallback, F-2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

import train_verifier_exp as tve  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="gate2_scores.npz path")
    parser.add_argument("--json", required=True, help="existing gate2_results.json")
    parser.add_argument("--out", required=True, help="regenerated JSON path")
    parser.add_argument("--check-only", action="store_true",
                        help="Print regenerated block + diff; do not write")
    args = parser.parse_args()

    blob = np.load(args.npz)
    calib = tve.calibrate_and_report(
        np.asarray(blob["s"], dtype=np.float64),
        np.asarray(blob["labels"], dtype=np.float64),
        np.asarray(blob["cross_tts"]),
    )
    with open(args.json, encoding="utf-8") as f:
        doc = json.load(f)
    old = doc.get("calibration", {})
    print("regenerated calibration block:")
    print(json.dumps(calib, indent=2))
    print("diff vs stored:")
    for key in sorted(set(old) | set(calib)):
        if old.get(key) != calib.get(key):
            print(f"  {key}: stored={old.get(key)!r} -> regenerated={calib.get(key)!r}")
    if args.check_only:
        return 0
    doc["calibration"] = calib
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
