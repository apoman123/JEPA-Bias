"""Unit tests: WS3 ZH utterance-level gate threshold resolution (regression).

Reproduces the confirmed WS3 bug: the ZH utt_n100 calibration split carries a
ceiling tie mass above the 1% deploy target (9/400 negatives pinned at the
1.0 disc-probability ceiling = 2.25%), so the strict smallest-feasible-
threshold rule (``pivot_protocol.threshold_at_fpr``) has NO feasible
threshold and returns the inert ``max+1`` sentinel (2.0): ``jepa_utt_gate``
fired on NOTHING (gate_tpr_true 0.0, hotword_recall == no_gate 0.3025) while
EN N=100 (0 negatives at the ceiling -> feasible 0.999998) and the ZH word
gate (isotonic PROBABILITY-space threshold) were unaffected.

The fix (``run_v2_zh._utt_deploy_threshold``) keeps the strict rule whenever
it is feasible (bit-identical threshold) and falls back to the documented
ceiling-aware rank rule (``jepa_bias.eval.recalibration.rank_threshold``,
Phase-4 discipline) when the tie mass makes the strict rule infeasible,
reporting the achieved-FPR overshoot honestly (never hidden).

Synthetic + hermetic: no data files, no GPU, CPU only. The split shapes
mirror the real cached ZH utt_n100 calibration blob (341/400 positives and
9/400 negatives at the ceiling).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

import pivot_protocol as pp  # noqa: E402  (experiments helper; needs sys.path above)
import run_v2_core as v2  # noqa: E402
import run_v2_zh as vzh  # noqa: E402


def _zh_like_split(rng, n_pos: int = 400, n_neg: int = 400,
                   n_pos_at_ceiling: int = 341,
                   n_neg_at_ceiling: int = 9):
    """Synthetic mirror of the ZH utt_n100 calibration split shape.

    Positives and a handful of negatives saturate at the 1.0 disc-probability
    ceiling (the real split: 341/400 pos, 9/400 neg at 1.0); the remainder
    spread sub-ceiling. Tie mass at the ceiling = 9/400 = 2.25% > 1% target.

    Returns:
        Tuple (stat, labels) -- utterance-level max statistics + 0/1 labels.
    """
    pos = np.concatenate([
        np.ones(n_pos_at_ceiling),
        0.90 + 0.09 * rng.random(n_pos - n_pos_at_ceiling),
    ])
    neg = np.concatenate([
        np.ones(n_neg_at_ceiling),
        0.80 + 0.19 * rng.random(n_neg - n_neg_at_ceiling),
    ])
    stat = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(np.int64)
    return stat, labels


def test_strict_rule_inert_when_ceiling_tie_mass_exceeds_target():
    """BUG REPRO: the strict rule returns the inert sentinel (max+1, TPR 0).

    With 9/400 negatives at the 1.0 ceiling, EVERY threshold <= 1.0 fires on
    all 9 tied negatives (FPR >= 2.25% > 1%) and every threshold > 1.0 fires
    on nothing -- so no feasible threshold exists and
    ``threshold_at_fpr`` falls through to ``max(scores) + 1.0``. A gate
    thresholded at the sentinel can never fire (statistics are bounded by
    1.0): output == no_gate, gate_tpr_true == 0.0.
    """
    rng = np.random.default_rng(0)
    stat, labels = _zh_like_split(rng)
    t, tpr, fpr = pp.threshold_at_fpr(stat, labels, 0.01)
    assert t == float(stat.max()) + 1.0 == 2.0
    assert tpr == 0.0
    assert fpr == 0.0


def test_utt_deploy_threshold_rank_fallback_fires_gate():
    """FIX: the rank fallback thresholds at the k-th highest negative.

    k = ceil(0.01 * 400) = 4; the 4th-highest negative sits in the 9-way
    ceiling tie, so ties fire together: achieved calibration FPR = 9/400 =
    2.25% (granularity-forced overshoot +1.25pp, reported), TPR = 341/400 =
    85.25% -- versus the inert sentinel's TPR 0.
    """
    rng = np.random.default_rng(0)
    stat, labels = _zh_like_split(rng)
    t, meta = vzh._utt_deploy_threshold(stat, labels, 0.01)
    assert meta["rule"] == "rank"
    assert meta["k"] == 4
    assert t == 1.0
    assert meta["tpr"] == pytest.approx(341 / 400)
    assert meta["fpr"] == pytest.approx(9 / 400)
    assert meta["overshoot"] == pytest.approx(9 / 400 - 0.01)
    assert meta["tie_mass_frac"] == pytest.approx(9 / 400)


def test_injection_fires_with_rank_threshold_not_with_sentinel():
    """The e2e decision path: sentinel injects NOTHING, rank threshold fires.

    Mirrors ``injection_lists("jepa_utt_gate", ...)``: with the strict-rule
    sentinel (2.0) even a ceiling-tied positive utterance injects nothing
    (the WS3 symptom: recall == no_gate); with the rank fallback (1.0) the
    ceiling item fires and the sub-ceiling item does not.
    """
    rng = np.random.default_rng(1)
    stat, labels = _zh_like_split(rng)
    t_sentinel, _, _ = pp.threshold_at_fpr(stat, labels, 0.01)
    t_rank, _meta = vzh._utt_deploy_threshold(stat, labels, 0.01)

    rows = [np.asarray([1.0, 0.4]), np.asarray([0.5, 0.3])]
    bl = [["a", "b"], ["c", "d"]]

    thr = {"car_word": {"0.01": 0.5},
           "utt": {("jepa", 100): t_sentinel, ("car", 100): t_sentinel},
           "jepa_word_gate": None}
    assert v2.injection_lists("jepa_utt_gate", rows, rows, bl, thr, 100) \
        == [[], []]

    thr["utt"][("jepa", 100)] = t_rank
    assert v2.injection_lists("jepa_utt_gate", rows, rows, bl, thr, 100) \
        == [bl[0], []]


def test_utt_deploy_threshold_strict_unchanged_when_feasible():
    """EN-N=100-like split (negatives never reach the ceiling): bit-identical.

    The fix must not move any feasible operating point -- the strict rule's
    threshold/tpr/fpr are returned unchanged (no EN/ZH-N0 regression).
    """
    rng = np.random.default_rng(2)
    stat = np.concatenate([
        np.ones(322),                      # positives at the ceiling
        0.75 + 0.24 * rng.random(78),      # sub-ceiling positives
        0.20 + 0.79 * rng.random(400),     # negatives (max < 1.0)
    ])
    labels = np.concatenate([np.ones(400), np.zeros(400)]).astype(np.int64)
    t_ref, tpr_ref, fpr_ref = pp.threshold_at_fpr(stat, labels, 0.01)
    t, meta = vzh._utt_deploy_threshold(stat, labels, 0.01)
    assert meta["rule"] == "strict"
    assert t == t_ref
    assert meta["tpr"] == tpr_ref
    assert meta["fpr"] == fpr_ref
    assert t < 1.0  # a real threshold, not the inert sentinel


def test_utt_deploy_threshold_zh_n0_style_stays_strict():
    """ZH-N=0-like split (positives at ceiling, NO negatives): stays strict.

    Tie mass 0.0 <= 1% -> the strict rule is feasible; the deployed N=0
    threshold (0.9997714 in the real artifact) is untouched by the fix.
    """
    rng = np.random.default_rng(3)
    stat = np.concatenate([
        np.ones(85),                       # positives at the ceiling (real: 85/400)
        0.90 + 0.09 * rng.random(315),     # sub-ceiling positives
        0.30 + 0.60 * rng.random(400),     # negatives (none at the ceiling)
    ])
    labels = np.concatenate([np.ones(400), np.zeros(400)]).astype(np.int64)
    t_ref, _, _ = pp.threshold_at_fpr(stat, labels, 0.01)
    t, meta = vzh._utt_deploy_threshold(stat, labels, 0.01)
    assert meta["rule"] == "strict"
    assert t == t_ref


def test_utt_deploy_threshold_degenerate_split_no_crash():
    """Degenerate split (no negatives): rank rule returns None -> legacy path.

    The fallback must not crash on splits where ``rank_threshold`` has no
    negatives to threshold against; the legacy ``threshold_at_fpr`` verdict
    (fire on everything at the max) is preserved.
    """
    stat = np.asarray([0.5, 0.6, 0.7])
    labels = np.asarray([1, 1, 1])
    t, meta = vzh._utt_deploy_threshold(stat, labels, 0.01)
    assert meta["rule"] == "strict_degenerate"
    assert t == 0.7
