"""Unit tests: v2.0 core experiment helpers (experiments/run_v2_core.py).

Covers the pure/deterministic pieces of the V2 precision-gate comparison
(docs/V2_PRECISION_PLAN.md Phases 0-3):

- subset sizing for the large-N distractor sweep;
- utterance-level max-statistic reduction (empty rows -> -inf);
- calibration candidate-list construction with word-list isolation;
- deterministic calibration-set slicing;
- injection-list decision rules for every gate arm;
- paired bootstrap CIs for per-item metric differences.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

import run_v2_core as v2  # noqa: E402  (experiments helper; needs sys.path above)


def test_subset_for_full_sets_small_n():
    """N in {0, 100} keep the full evaluation sets."""
    assert v2.subset_for(0, 400, 300) == (400, 300)
    assert v2.subset_for(100, 400, 300) == (400, 300)


def test_subset_for_large_n_capped():
    """N=500/1000 cap the item counts and never exceed availability."""
    assert v2.subset_for(500, 400, 300) == (250, 200)
    assert v2.subset_for(1000, 400, 300) == (150, 100)
    assert v2.subset_for(1000, 80, 50) == (80, 50)


def test_utt_rows_max_and_empty():
    """The utt statistic is the per-row max; empty rows map to -inf."""
    rows = [[0.2, 0.9, 0.1], [], [0.5]]
    out = v2._utt_rows(rows)
    assert out[0] == 0.9
    assert np.isneginf(out[1])
    assert out[2] == 0.5


def test_cal_subset_indices_deterministic():
    """Slicing keeps the first n of each class in stable order."""
    items = [{"class": "present"}] * 3 + [{"class": "absent"}] * 3
    idx = v2.cal_subset_indices(items, 2, 1)
    assert idx == [0, 1, 3]
    assert idx == v2.cal_subset_indices(items, 2, 1)


def test_build_cal_candidate_lists_isolation_and_size():
    """Calibration lists carry the query first and exclude isolated words."""
    vocab = {"core": ["alpha", "beta", "gamma", "delta"],
             "distractors": ["eps", "zeta", "eta", "theta"]}
    items = [{"text": "BETA IS HERE", "word": "query"}]
    lists = v2.build_cal_candidate_lists(vocab, items, 4,
                                         exclude_words={"beta", "query"})
    assert len(lists) == 1
    assert lists[0][0] == "query"
    assert "beta" not in lists[0]
    assert "query" not in lists[0][1:]
    # pool = core+distractors minus exclusions = 6 words -> query + 3
    assert len(lists[0]) == 4


def _synth_thr():
    """Build a synthetic threshold dict for the injection-rule tests.

    Returns:
        Dict shaped like :func:`run_v2_core.compute_gate_thresholds` output.
    """
    from prever_bias.models.calibrator import CalibratedGate, GateConfig, IsotonicCalibrator

    scores = np.asarray([0.1] * 40 + [0.9] * 40)
    labels = np.asarray([0] * 40 + [1] * 40)
    gate = CalibratedGate(calibrator=IsotonicCalibrator(),
                          config=GateConfig(target_fpr=0.01))
    gate.fit(scores, labels)
    return {"car_word": {"0.01": 0.5, "0.05": 0.4},
            "utt": {("car", 100): 0.6, ("jepa", 100): 0.7,
                    ("car", 0): 0.6, ("jepa", 0): 0.7},
            "jepa_word_gate": gate}


def test_injection_lists_no_gate_and_boost():
    """no_gate injects nothing; always_boost injects every candidate."""
    thr = _synth_thr()
    bl = [["w1", "w2", "w3"]]
    assert v2.injection_lists("no_gate", [], [], bl, thr, 100) == [[]]
    assert v2.injection_lists("always_boost", [], [], bl, thr, 100) == [bl[0]]


def test_injection_lists_word_thresholds():
    """Word-level arms keep exactly the candidates above their thresholds."""
    thr = _synth_thr()
    disc = [np.asarray([0.95, 0.05, 0.95])]
    car = [np.asarray([0.8, 0.2, 0.6])]
    bl = [["a", "b", "c"]]
    kept_car = v2.injection_lists("car_word_gate", disc, car, bl, thr, 100)
    assert kept_car == [["a", "c"]]
    kept_jepa = v2.injection_lists("jepa_word_gate", disc, car, bl, thr, 100)
    # calibrated P(present) at 0.95 >= the 1%-FPR probability threshold
    assert kept_jepa == [["a", "c"]]


def test_injection_lists_utt_rules():
    """Utt-level arms inject everything iff the max statistic clears tau."""
    thr = _synth_thr()
    bl = [["a", "b"]]
    hi_disc = [np.asarray([0.9, 0.2])]
    lo_disc = [np.asarray([0.3, 0.1])]
    hi_car = [np.asarray([0.8, 0.1])]
    lo_car = [np.asarray([0.2, 0.1])]
    assert v2.injection_lists("jepa_utt_gate", hi_disc, hi_car, bl, thr, 100) == [bl[0]]
    assert v2.injection_lists("jepa_utt_gate", lo_disc, lo_car, bl, thr, 100) == [[]]
    assert v2.injection_lists("car_utt_gate", hi_disc, hi_car, bl, thr, 100) == [bl[0]]
    assert v2.injection_lists("car_utt_gate", hi_disc, lo_car, bl, thr, 100) == [[]]


def test_injection_lists_empty_rows_never_fire():
    """Anti items at N=0 (empty candidate rows) are never injected."""
    thr = _synth_thr()
    rows = [np.asarray([])]
    bl = [[]]
    for arm in ("car_utt_gate", "jepa_utt_gate", "car_word_gate", "jepa_word_gate"):
        disc = rows if "jepa" in arm else [np.asarray([0.0])]
        car = rows if "car" in arm else [np.asarray([0.0])]
        assert v2.injection_lists(arm, disc, car, bl, thr, 0) == [[]]


def test_injection_lists_unknown_arm_raises():
    """An unknown arm name fails loudly."""
    thr = _synth_thr()
    try:
        v2.injection_lists("mystery_gate", [], [], [["a"]], thr, 100)
    except KeyError:
        return
    raise AssertionError("expected KeyError for unknown arm")


def test_paired_bootstrap_ci_covers_zero_for_identical():
    """Identical per-item series give a CI containing zero."""
    x = [0.5, 0.2, 0.9, 0.1] * 30
    out = v2.paired_bootstrap_ci(x, x, n_boot=500, seed=1)
    assert out["diff_mean"] == 0.0
    lo, hi = out["ci95"]
    assert lo <= 0.0 <= hi


def test_paired_bootstrap_ci_direction():
    """A strictly better arm A yields a positive difference with CI > 0."""
    a = [0.8] * 80
    b = [0.4] * 80
    out = v2.paired_bootstrap_ci(a, b, n_boot=500, seed=2)
    assert out["diff_mean"] == 0.4
    assert out["ci95"][0] > 0.0


def test_pooled_wer_boot_split_point_estimate():
    """The split bootstrap point estimate matches the ED-weighted pooled WERs."""
    # arm A: pos ED 2/1 over refs 10/10, anti ED 1/0 over refs 5/5 -> 4/30
    # arm B: pos ED 4/3 over refs 10/10, anti ED 2/2 over refs 5/5 -> 11/30
    out = v2._pooled_wer_boot_split(
        [2, 1], [10, 10], [1, 0], [5, 5],
        [4, 3], [10, 10], [2, 2], [5, 5],
        n_boot=200, seed=3)
    expected = 4 / 30.0 - 11 / 30.0
    assert abs(out["diff_mean"] - round(expected, 4)) < 1e-9
    assert out["n_pos"] == 2 and out["n_anti"] == 2


def test_retrieval_recall_at_k():
    """Top-K retrieval recall counts items whose true word ranks inside K."""
    car = [np.asarray([0.1, 0.9, 0.5]), np.asarray([0.7, 0.2, 0.3])]
    bl = [["a", "b", "c"], ["d", "e", "f"]]
    out = v2.retrieval_recall_at_k(car, bl, ["a", "d"], k_grid=(1, 2, 3))
    # item 1: 'a' ranks 3rd (0.1); item 2: 'd' ranks 1st (0.7)
    assert out["1"] == 0.5
    assert out["2"] == 0.5
    assert out["3"] == 1.0
    assert out["n_pos"] == 2


def test_pivot_hybrid_filename_convention():
    """Pivot hybrid caches are named by DISTRACTOR count (n20), not total cands."""
    assert v2.HYBRID_N_DISTRACT == v2.HYBRID_N_CAND - 1 == 20
    assert v2.HYBRID_SEED == 777


def test_hybrid_blob_finds_pivot_naming(tmp_path, monkeypatch):
    """hybrid_blob must locate the pivot cache named ``..._n20_..._cal800.json``.

    Regression guard: the wave-1 calscore stage crashed because the path was
    built with the TOTAL candidate count (n21) instead of the pivot's
    distractor-count naming (n20).

    Hermetic: BOTH cache roots are redirected to tmp_path so the test does
    not depend on whether a real v2 CAR cache happens to exist on the host
    (it does on the compute server, which made the unpatched version
    environment-dependent).
    """
    import json
    (tmp_path / "hybrid_cand_v1_n20_s777_cal800.json").write_text(
        json.dumps({"cand_words": [["w"]], "disc": [[0.5]], "conf": [[1.0]]}))
    monkeypatch.setattr(v2, "PIVOT_CACHE", tmp_path)
    monkeypatch.setattr(v2, "V2_DIR", tmp_path / "v2dir")
    ctx = {"tag": "v2", "model": None, "cal_items": [], "cal_waves": []}
    try:
        v2.hybrid_blob(ctx)
    except RuntimeError as exc:
        # disc blob WAS found; the only acceptable failure is the separate
        # (v2-scoped) CAR cache, never "pivot hybrid cache missing".
        assert "hybrid CAR cache missing" in str(exc), str(exc)
    else:
        raise AssertionError("expected the CAR-cache RuntimeError")