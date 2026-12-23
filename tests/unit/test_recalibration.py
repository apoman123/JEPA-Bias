"""Unit tests: operating-point recalibration (Phase-4 Ablation A)."""

from __future__ import annotations

import numpy as np
import pytest

from prever_bias.eval.recalibration import (
    ceiling_tie_mass,
    operating_point_frontier,
    rank_threshold,
    strict_feasibility,
    strict_threshold,
)


@pytest.fixture()
def saturated_split():
    """Mimic the N=1000 calibration split: 2 negatives pinned at the 1.0 ceiling."""
    rng = np.random.default_rng(0)
    # Deterministic sub-ceiling spreads so only the pinned entries hit 1.0.
    pos = np.concatenate([np.ones(124), 0.80 + 0.10 * rng.random(26)])
    neg = np.concatenate([np.ones(2), 0.30 + 0.40 * rng.random(148)])
    return pos.tolist() + neg.tolist(), [1] * 150 + [0] * 150


def test_ceiling_tie_mass(saturated_split):
    scores, labels = saturated_split
    diag = ceiling_tie_mass(scores, labels)
    assert diag["max_score"] == 1.0
    assert diag["n_neg_at_max"] == 2
    assert diag["tie_mass_frac"] == pytest.approx(2 / 150, abs=1e-5)
    assert diag["granularity"] == pytest.approx(1 / 150, abs=1e-5)


def test_strict_infeasible_at_1pct(saturated_split):
    scores, labels = saturated_split
    feas = strict_feasibility(scores, labels, 0.01)
    assert feas["strict_feasible"] is False
    out = strict_threshold(scores, labels, 0.01)
    assert out["feasible"] is False
    assert out["threshold"] == pytest.approx(2.0)  # max+1 sentinel
    assert out["tpr"] == 0.0


def test_strict_feasible_at_5pct(saturated_split):
    scores, labels = saturated_split
    out = strict_threshold(scores, labels, 0.05)
    assert out["feasible"] is True
    assert out["fpr"] <= 0.05
    assert out["tpr"] > 0.8


def test_rank_threshold_recovers_recall(saturated_split):
    scores, labels = saturated_split
    out = rank_threshold(scores, labels, 0.01)
    assert out["k"] == 2  # ceil(0.01 * 150)
    assert out["threshold"] == 1.0  # 2nd-highest negative
    assert out["fpr_achieved"] == pytest.approx(2 / 150, abs=1e-5)
    assert out["tpr"] == pytest.approx(124 / 150, abs=1e-3)
    assert out["overshoot"] == pytest.approx(2 / 150 - 0.01, abs=1e-5)


def test_rank_threshold_clean_split_matches_strict():
    rng = np.random.default_rng(1)
    pos = rng.normal(0.9, 0.1, 400)
    neg = rng.normal(0.4, 0.2, 400)
    scores = np.clip(np.concatenate([pos, neg]), 0, 1).tolist()
    labels = [1] * 400 + [0] * 400
    strict = strict_threshold(scores, labels, 0.01)
    rank = rank_threshold(scores, labels, 0.01)
    assert strict["feasible"] is True
    # on a non-saturated split both rules land in the same operating region
    assert abs(rank["fpr_achieved"] - strict["fpr"]) <= 0.01


def test_frontier_covers_grid(saturated_split):
    scores, labels = saturated_split
    targets = [0.0025, 0.005, 0.01, 0.02, 0.05, 0.10]
    rows = operating_point_frontier(scores, labels, targets)
    assert [r["target_fpr"] for r in rows] == targets
    for r in rows:
        assert r["strict"]["feasible"] == (r["tie_mass_frac"] <= r["target_fpr"])
        assert r["rank"]["threshold"] is not None
        assert r["rank"]["tpr"] >= 0.0


def test_degenerate_no_negatives():
    out = rank_threshold([0.9, 0.8], [1, 1], 0.01)
    assert out["threshold"] is None
    out2 = strict_threshold([0.9], [1], 0.01)
    assert out2["feasible"] is False