"""Unit tests: verifier metrics (AUC/FPR@TPR/ECE/separation) and attribution."""

import math

import numpy as np
import pytest

from prever_bias.eval.attribution import (
    attribution_table,
    hallucination_curve,
    pearson,
    residual_outcome_correlation,
    spearman,
)
from prever_bias.eval.verifier_eval import (
    calibration_curve,
    ece,
    fpr_at_tpr,
    roc_auc,
    score_separation,
)


def test_auc_perfect_separation():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert roc_auc(scores, labels) == 1.0


def test_auc_all_tied_is_half():
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([0, 1, 0, 1])
    assert roc_auc(scores, labels) == 0.5


def test_auc_anti_perfect():
    scores = np.array([0.9, 0.8])
    labels = np.array([1, 0])
    # positives score lower than negatives -> AUC 0
    assert roc_auc(np.array([0.1, 0.2]), np.array([1, 0])) == 0.0


def test_auc_requires_both_classes():
    with pytest.raises(ValueError):
        roc_auc(np.array([0.1, 0.2]), np.array([0, 0]))


def test_fpr_at_tpr_clean_separation():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    assert fpr_at_tpr(scores, labels, 0.95) == 0.0


def test_fpr_at_tpr_partial():
    # only t=0.55 reaches TPR 1.0; one negative (0.9) sits above it -> FPR 0.5
    scores = np.array([0.6, 0.55, 0.9, 0.1])
    labels = np.array([1, 1, 0, 0])
    assert fpr_at_tpr(scores, labels, 0.95) == 0.5


def test_ece_perfectly_calibrated_coin_flip():
    probs = np.array([0.5, 0.5])
    labels = np.array([1.0, 0.0])
    assert ece(probs, labels) == pytest.approx(0.0, abs=1e-9)


def test_ece_overconfident():
    probs = np.array([0.9, 0.9, 0.9, 0.9])
    labels = np.array([1.0, 0.0, 1.0, 0.0])
    # conf 0.9 vs acc 0.5 -> ECE 0.4
    assert ece(probs, labels) == pytest.approx(0.4, abs=1e-9)


def test_ece_range_random():
    rng = np.random.default_rng(0)
    probs = rng.random(200)
    labels = (rng.random(200) < probs).astype(np.float64)
    assert 0.0 <= ece(probs, labels) <= 1.0


def test_calibration_curve_covers_all():
    rng = np.random.default_rng(1)
    probs = rng.random(100)
    labels = (rng.random(100) < 0.5).astype(np.float64)
    curve = calibration_curve(probs, labels, n_bins=5)
    assert sum(b["count"] for b in curve) == 100


def test_separation_sign_and_infinite():
    pos = np.array([2.0, 2.2, 1.8])
    neg = np.array([0.0, 0.1, -0.1])
    assert score_separation(pos, neg) > 0
    assert score_separation(np.array([1.0, 1.0]), np.array([0.0, 0.0])) == float("inf")
    assert score_separation(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0


def test_separation_requires_both():
    with pytest.raises(ValueError):
        score_separation(np.array([1.0]), np.array([]))


def test_pearson_and_spearman_monotone():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([10.0, 20.0, 30.0, 40.0])
    assert pearson(x, y) == pytest.approx(1.0)
    assert spearman(x, y) == pytest.approx(1.0)
    assert spearman(x, -y) == pytest.approx(-1.0)


def test_spearman_ties():
    x = np.array([1.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 3.0])
    rho = spearman(x, y)
    # ranks x = [1.5, 1.5, 3]; rho = 1.5 / (sqrt(1.5) * sqrt(2)) ~ 0.866
    assert rho == pytest.approx(0.866, abs=0.01)


def test_spearman_zero_variance_nan():
    assert math.isnan(spearman(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])))


def test_residual_outcome_correlation_direction():
    residuals = np.array([0.1, 0.2, 0.8, 0.9])
    outcomes = np.array([1.0, 1.0, 0.0, 0.0])
    rho = residual_outcome_correlation(residuals, outcomes)
    # small residual <-> present: strongly negative (ties in outcomes soften |rho|)
    assert rho < -0.8


def test_hallucination_curve_sorted():
    curve = hallucination_curve([2000, 500, 1000], [0.3, 0.1, 0.2])
    assert [p["n"] for p in curve] == [500, 1000, 2000]
    with pytest.raises(ValueError):
        hallucination_curve([1, 2], [0.1])


def test_attribution_table_diagnoses():
    # median residual = 0.5 -> hi: [T, F, T, F]
    residuals = np.array([0.8, 0.2, 0.9, 0.1])
    outcomes = np.array([1.0, 1.0, 0.0, 0.0])
    lms = np.array([0.1, 0.1, 0.9, 0.1])
    table = attribution_table(residuals, outcomes, lm_priors=lms)
    diags = [row["diagnosis"] for row in table]
    assert diags[0] == "encoder_problem"      # present + high residual
    assert diags[1] == "ideal_present"        # present + low residual
    assert diags[2] == "prior_overwhelmed"    # absent + high residual + high LM prior
    assert diags[3] == "gate_miscalibration"  # absent + low residual
    assert len(table) == 4
    assert all(row["index"] == i for i, row in enumerate(table))