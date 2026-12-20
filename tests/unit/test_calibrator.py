"""Unit tests: isotonic/Platt calibration and the target-FPR gate."""

import numpy as np
import pytest

from prever_bias.models.calibrator import (
    CalibratedGate,
    GateConfig,
    IsotonicCalibrator,
    PlattCalibrator,
    _pava,
)


def test_pava_monotone_and_weighted():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    out = _pava(y, w)
    assert all(out[i] <= out[i + 1] + 1e-12 for i in range(len(out) - 1))


def test_isotonic_predictions_monotone_in_score():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(-2, 1, 50), rng.normal(2, 1, 50)])
    labels = (scores > 0).astype(np.float64)
    cal = IsotonicCalibrator().fit(scores, labels)
    grid = np.linspace(-4, 4, 33)
    probs = cal.predict(grid)
    diffs = np.diff(probs)
    assert (diffs >= -1e-9).all()  # non-decreasing
    assert probs.min() >= 0.0 and probs.max() <= 1.0


def test_isotonic_separable_extremes():
    scores = np.array([-2.0, -1.0, 1.0, 2.0])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    cal = IsotonicCalibrator().fit(scores, labels)
    assert cal.predict(np.array([2.0]))[0] > cal.predict(np.array([-2.0]))[0]


def test_platt_sign_and_range():
    # non-separable data: Newton converges to finite (a, b)
    scores = np.array([-2.0, -1.0, 1.0, 2.0, -1.5, 1.5, 0.5, -0.5])
    labels = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    cal = PlattCalibrator().fit(scores, labels)
    assert cal.a_ > 0  # higher score -> higher probability
    p = cal.predict(np.array([-3.0, 0.0, 3.0]))
    assert (p >= 0).all() and (p <= 1).all()  # sigmoid may saturate to 1.0 in fp
    assert p[0] < p[1] < p[2]


def test_platt_unfitted_raises():
    with pytest.raises(RuntimeError):
        PlattCalibrator().predict(np.array([1.0]))


def test_gate_threshold_in_probability_space():
    rng = np.random.default_rng(1)
    scores = np.concatenate([rng.normal(2, 0.5, 40), rng.normal(-2, 0.5, 60)])
    labels = np.concatenate([np.ones(40), np.zeros(60)])
    gate = CalibratedGate(PlattCalibrator(), GateConfig(target_fpr=0.05))
    gate.fit(scores, labels)
    probs = gate.predict_proba(scores)
    neg_fpr = float((probs[labels == 0] >= gate.threshold).mean())
    assert neg_fpr <= 0.05 + 1e-9
    # separation is large: positives should verify
    assert gate.verify(scores[labels == 1]).mean() > 0.9


def test_gate_requires_both_classes():
    scores = np.array([0.1, 0.2, 0.3])
    labels = np.array([0.0, 0.0, 0.0])
    gate = CalibratedGate(IsotonicCalibrator(), GateConfig())
    with pytest.raises(ValueError):
        gate.fit(scores, labels)


def test_gate_min_occurrences():
    gate = CalibratedGate(IsotonicCalibrator(), GateConfig(min_val_occurrences=10))
    with pytest.raises(ValueError):
        gate.fit(np.array([0.1, 0.9]), np.array([0.0, 1.0]))