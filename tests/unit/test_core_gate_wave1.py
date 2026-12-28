"""Wave-1 core-gate regression tests (docs/AUDIT_core_gate.md F-2).

- ``CalibratedGate.fit`` must flag (not silently return) an infeasible
  max-probability threshold when no threshold meets the target FPR.
- EN (``run_v2_core``) and ZH (``run_v2_zh``) utterance-level deployment
  thresholds must resolve identically: strict rule when feasible, rank
  fallback with honest overshoot when ceiling tie mass makes it infeasible.
- ``calibrate_and_report`` must report calibration-split achieved FPR and
  infeasibility next to every target FPR.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

import run_v2_core as v2  # noqa: E402
import run_v2_zh as vzh  # noqa: E402
from jepa_bias.models.calibrator import (  # noqa: E402
    CalibratedGate,
    GateConfig,
    IsotonicCalibrator,
    PlattCalibrator,
)


def test_gate_feasible_reports_achieved_rates():
    scores = np.concatenate([np.full(40, 2.0), np.full(60, -2.0)])
    labels = np.concatenate([np.ones(40), np.zeros(60)])
    gate = CalibratedGate(PlattCalibrator(), GateConfig(target_fpr=0.05))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # feasible fit must not warn
        gate.fit(scores, labels)
    assert gate.infeasible is False
    assert gate.achieved_fpr is not None and gate.achieved_fpr <= 0.05 + 1e-12
    assert gate.achieved_tpr is not None and gate.achieved_tpr > 0.9


def test_gate_infeasible_flagged_with_warning():
    # Every negative out-scores every positive: no probability threshold
    # can keep FPR <= 1% (all thresholds admit all negatives).
    scores = np.concatenate([np.full(20, 0.0), np.full(20, 5.0)])
    labels = np.concatenate([np.ones(20), np.zeros(20)])
    gate = CalibratedGate(IsotonicCalibrator(), GateConfig(target_fpr=0.01))
    with pytest.warns(UserWarning, match="no threshold achieves target FPR"):
        gate.fit(scores, labels)
    assert gate.infeasible is True
    # Isotonic pools the fully reversed split to a single 0.5 knot; the
    # fallback is that maximum calibrated probability.
    assert gate.threshold == 0.5
    assert gate.achieved_fpr == 1.0  # >> target; must not be hidden
    assert gate.achieved_tpr == 1.0


def test_gate_infeasible_is_backward_compatible():
    """fit still returns self and verify() still works on the fallback."""
    scores = np.concatenate([np.full(20, 0.0), np.full(20, 5.0)])
    labels = np.concatenate([np.ones(20), np.zeros(20)])
    gate = CalibratedGate(IsotonicCalibrator(), GateConfig(target_fpr=0.01))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert gate.fit(scores, labels) is gate
    # Pooled 0.5 knot: fallback admits everything (the point of flagging).
    assert gate.verify(np.array([5.0, 0.0])).tolist() == [True, True]


def _saturated_split(rng, n_pos=400, n_neg=400, neg_at_ceiling=9):
    pos = np.concatenate([np.ones(n_pos - 341), rng.uniform(0.1, 0.9, 341)])
    pos[:341] = 1.0
    neg = rng.uniform(0.1, 0.9, n_neg)
    neg[:neg_at_ceiling] = 1.0
    return np.concatenate([pos, neg]), np.concatenate(
        [np.ones(n_pos), np.zeros(n_neg)]
    )


def test_utt_deploy_threshold_en_zh_parity_rank_fallback():
    rng = np.random.default_rng(3)
    stat, labels = _saturated_split(rng)  # tie mass 9/400 = 2.25% > 1%
    t_en, meta_en = v2._utt_deploy_threshold(stat, labels, 0.01)
    t_zh, meta_zh = vzh._utt_deploy_threshold(stat, labels, 0.01)
    assert t_en == t_zh
    assert meta_en == meta_zh
    assert meta_en["rule"] == "rank"
    assert meta_en["target_fpr"] == 0.01
    assert meta_en["fpr"] > 0.01  # honest overshoot, not hidden
    assert meta_en["overshoot"] == pytest.approx(meta_en["fpr"] - 0.01)
    assert t_en < 2.0  # fires on something (strict sentinel would be 2.0)


def test_utt_deploy_threshold_en_zh_parity_strict():
    rng = np.random.default_rng(4)
    stat = np.concatenate([rng.normal(0.9, 0.05, 100), rng.normal(0.1, 0.05, 100)])
    labels = np.concatenate([np.ones(100), np.zeros(100)])
    t_en, meta_en = v2._utt_deploy_threshold(stat, labels, 0.01)
    t_zh, meta_zh = vzh._utt_deploy_threshold(stat, labels, 0.01)
    assert t_en == t_zh
    assert meta_en == meta_zh
    assert meta_en["rule"] == "strict"
    assert meta_en["fpr"] <= 0.01 + 1e-12


def test_zh_reexports_shared_core_implementation():
    """ZH no longer carries its own copy of the fallback logic."""
    assert vzh._utt_deploy_threshold is v2._utt_deploy_threshold


def test_calibrate_and_report_reports_infeasibility_and_calib_fpr():
    import train_verifier_exp as tve

    rng = np.random.default_rng(7)
    # Separable halves: feasible at every alpha in ALPHAS.
    scores = np.concatenate([rng.normal(2.0, 0.4, 300), rng.normal(-2.0, 0.4, 300)])
    labels = np.concatenate([np.ones(300), np.zeros(300)])
    out = tve.calibrate_and_report(scores, labels, np.zeros(600, dtype=bool))
    for name in ("isotonic", "platt"):
        for a, block in out[f"gate_{name}"].items():
            assert block["target_fpr"] == float(a)
            assert block["infeasible"] is False
            assert block["calib_achieved_fpr"] <= float(a) + 1e-9
            assert block["calib_achieved_tpr"] is not None
