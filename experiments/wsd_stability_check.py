"""Stability check for a size-matched pretrain run (WS-D overnight driver).

Reads the pretrain ``history.json`` and asserts the final step has a finite
``l_pred`` and anchor utilization entropy fraction > 0.5 (S 960h reference
ended at 0.977). Exit 0 = stable, 1 = unstable (driver logs a WARN).

Usage:
    .venv-gpu/bin/python experiments/wsd_stability_check.py <history.json>
"""

from __future__ import annotations

import json
import math
import sys


def main() -> int:
    """Check final-step stability of a pretrain history."""
    h = json.load(open(sys.argv[1]))
    last = h["history"][-1]
    ok = math.isfinite(last["l_pred"]) and last.get("anchor_entropy_frac", 0) > 0.5
    print(f"[overnight] stability: step={last['step']} l_pred={last['l_pred']} "
          f"anchor_frac={last.get('anchor_entropy_frac')} ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())