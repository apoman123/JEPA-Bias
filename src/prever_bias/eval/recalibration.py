"""Operating-point recalibration for saturated gate statistics (Phase-4 Ablation A).

Root cause (WS1 wave-2, docs/V2_FULL_EXPERIMENT_PROGRAM.md): at large N the
utterance-level max statistic saturates -- disc-head probabilities pile up at
the 1.0 ceiling (max over N candidate scores). When the tie mass at the
ceiling exceeds the target FPR (N=1000 calibration split: 2/150 negatives at
1.0 = 1.33% > 1% target), the strict "smallest feasible threshold" rule
(:func:`prever_bias.eval.recalibration` counterpart of
``experiments/pivot_protocol.threshold_at_fpr``) has no feasible threshold and
returns the infeasible sentinel (max+1): the gate goes inert and the recall
gain vanishes even though discrimination is intact (AUC 0.9819).

This module provides the diagnosis and the two recalibration rules used by
``experiments/run_phase4_ablations.py``:

- :func:`strict_feasibility` -- granularity / ceiling-tie-mass diagnosis and
  the strict-rule feasibility verdict (P4.4 false-accept control curve);
- :func:`rank_threshold` -- ceiling-aware rank-based rule: allow
  ``k = ceil(target_fpr * n_neg)`` negatives, threshold at the k-th highest
  calibration negative; ties may push the achieved FPR slightly above the
  target (reported honestly, never silently);
- :func:`operating_point_frontier` -- strict + rank operating points over a
  target-FPR grid for one calibration split.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _as_arrays(scores: Sequence[float], labels: Sequence[int]):
    """Convert score/label sequences to float64/int64 numpy arrays.

    Args:
        scores: Raw gate statistics (higher = more present).
        labels: 1 = present, 0 = absent-type negative.

    Returns:
        Tuple (scores, labels) as 1-D numpy arrays.
    """
    return (
        np.asarray(scores, dtype=np.float64).ravel(),
        np.asarray(labels, dtype=np.int64).ravel(),
    )


def ceiling_tie_mass(scores: Sequence[float], labels: Sequence[int]) -> dict:
    """Diagnose the tie mass at the score ceiling (saturation fingerprint).

    Args:
        scores: Raw gate statistics.
        labels: 1 = present, 0 = negative.

    Returns:
        Dict with ``max_score``, ``n_neg``, ``n_neg_at_max``,
        ``tie_mass_frac`` (negatives at the max / n_neg), ``granularity``
        (1 / n_neg -- the smallest resolvable strict FPR step), and
        ``n_pos_at_max``.
    """
    s, l = _as_arrays(scores, labels)
    neg = s[l == 0]
    pos = s[l == 1]
    smax = float(s.max()) if s.size else float("nan")
    n_neg = int((l == 0).sum())
    n_at_max = int((neg >= smax).sum()) if n_neg else 0
    return {
        "max_score": smax,
        "n_neg": n_neg,
        "n_pos": int((l == 1).sum()),
        "n_neg_at_max": n_at_max,
        "n_pos_at_max": int((pos >= smax).sum()) if pos.size else 0,
        "tie_mass_frac": round(n_at_max / n_neg, 6) if n_neg else None,
        "granularity": round(1.0 / n_neg, 6) if n_neg else None,
    }


def strict_feasibility(scores: Sequence[float], labels: Sequence[int],
                       target_fpr: float) -> dict:
    """Verdict on whether the strict target-FPR rule is feasible.

    The strict rule (smallest unique score threshold with empirical FPR <=
    target) is feasible iff the tie mass at the global score ceiling fits the
    target budget: ``n_neg_at_max / n_neg <= target_fpr``. When infeasible,
    the strict rule returns the sentinel (max+1, TPR 0) -- the inert-gate
    failure mode observed at N=1000 with a 1% target.

    Args:
        scores: Raw gate statistics (calibration split).
        labels: 1 = present, 0 = negative.
        target_fpr: Target false-accept rate.

    Returns:
        Dict with ``target_fpr``, ``tie_mass_frac``, ``granularity``,
        ``min_feasible_target`` (tie-mass fraction -- the smallest strict
        target that is feasible), ``strict_feasible`` (bool), and
        ``negatives_at_ceiling``.
    """
    diag = ceiling_tie_mass(scores, labels)
    tie = diag["tie_mass_frac"]
    feasible = bool(tie is not None and tie <= target_fpr)
    return {
        "target_fpr": target_fpr,
        "tie_mass_frac": tie,
        "granularity": diag["granularity"],
        "negatives_at_ceiling": diag["n_neg_at_max"],
        "min_feasible_target": tie,
        "strict_feasible": feasible,
    }


def rank_threshold(scores: Sequence[float], labels: Sequence[int],
                   target_fpr: float) -> dict:
    """Ceiling-aware rank-based threshold (recalibration rule R).

    Allows ``k = max(1, ceil(target_fpr * n_neg))`` false accepts and sets the
    threshold at the k-th highest calibration negative score. Ties at the
    threshold fire together, so the achieved FPR can exceed ``target_fpr``
    when the tie mass straddles k -- ``fpr_achieved`` reports the truth.

    Args:
        scores: Raw gate statistics (calibration split).
        labels: 1 = present, 0 = negative.
        target_fpr: Target false-accept rate.

    Returns:
        Dict with ``threshold``, ``k``, ``fpr_achieved``, ``tpr``,
        ``target_fpr``, ``n_neg``, ``overshoot`` (fpr_achieved - target_fpr,
        can be <= 0). Returns ``threshold = None`` when there are no
        negatives or no positives to threshold against.
    """
    s, l = _as_arrays(scores, labels)
    neg = np.sort(s[l == 0])[::-1]
    pos = s[l == 1]
    n_neg = int(neg.size)
    if n_neg == 0 or pos.size == 0:
        return {
            "threshold": None, "k": None, "fpr_achieved": None, "tpr": None,
            "target_fpr": target_fpr, "n_neg": n_neg, "overshoot": None,
        }
    k = max(1, math.ceil(target_fpr * n_neg))
    k = min(k, n_neg)
    thr = float(neg[k - 1])
    fpr = float((neg >= thr).mean())
    tpr = float((pos >= thr).mean())
    return {
        "threshold": thr,
        "k": k,
        "fpr_achieved": round(fpr, 6),
        "tpr": round(tpr, 4),
        "target_fpr": target_fpr,
        "n_neg": n_neg,
        "overshoot": round(fpr - target_fpr, 6),
    }


def strict_threshold(scores: Sequence[float], labels: Sequence[int],
                     target_fpr: float) -> dict:
    """Strict smallest-feasible-threshold rule (reference; may be inert).

    Mirrors ``experiments/pivot_protocol.threshold_at_fpr`` semantics: the
    smallest unique score threshold with empirical FPR <= target; when no
    threshold is feasible, the sentinel ``max+1`` (TPR 0, inert gate) is
    returned with ``feasible=False`` so callers can diagnose saturation.

    Args:
        scores: Raw gate statistics (calibration split).
        labels: 1 = present, 0 = negative.
        target_fpr: Target false-accept rate.

    Returns:
        Dict with ``threshold``, ``tpr``, ``fpr``, ``target_fpr``,
        ``feasible`` (bool), ``n_neg``, ``k_allowed`` (floor(target*n_neg)).
    """
    s, l = _as_arrays(scores, labels)
    neg = s[l == 0]
    pos = s[l == 1]
    n_neg = int(neg.size)
    if n_neg == 0 or pos.size == 0:
        return {"threshold": None, "tpr": None, "fpr": None,
                "target_fpr": target_fpr, "feasible": False,
                "n_neg": n_neg, "k_allowed": None}
    k_allowed = int(math.floor(target_fpr * n_neg))
    for t in np.unique(s):
        fpr = float((neg >= t).mean())
        if fpr <= target_fpr:
            return {
                "threshold": float(t),
                "tpr": round(float((pos >= t).mean()), 4),
                "fpr": round(fpr, 6),
                "target_fpr": target_fpr,
                "feasible": True,
                "n_neg": n_neg,
                "k_allowed": k_allowed,
            }
    return {
        "threshold": float(s.max()) + 1.0,
        "tpr": 0.0,
        "fpr": 0.0,
        "target_fpr": target_fpr,
        "feasible": False,
        "n_neg": n_neg,
        "k_allowed": k_allowed,
    }


def operating_point_frontier(scores: Sequence[float], labels: Sequence[int],
                             targets: Sequence[float]) -> list[dict]:
    """Strict + rank operating points over a target-FPR grid (P4.4 curve).

    Args:
        scores: Raw gate statistics (one calibration split).
        labels: 1 = present, 0 = negative.
        targets: Target-FPR grid (e.g. 0.0025 .. 0.10).

    Returns:
        List of per-target dicts: target, strict rule {threshold, tpr, fpr,
        feasible}, rank rule {threshold, k, tpr, fpr_achieved, overshoot},
        plus the ceiling/granularity diagnosis.
    """
    diag = ceiling_tie_mass(scores, labels)
    out = []
    for a in targets:
        strict = strict_threshold(scores, labels, float(a))
        rank = rank_threshold(scores, labels, float(a))
        out.append({
            "target_fpr": float(a),
            "strict": strict,
            "rank": rank,
            "tie_mass_frac": diag["tie_mass_frac"],
            "granularity": diag["granularity"],
        })
    return out