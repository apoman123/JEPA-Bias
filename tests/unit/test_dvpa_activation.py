"""Unit tests: DVPA confidence-activated decoding (Lin et al., Proc.
Interspeech 2025, §2.3) mechanism + ``dvpa_conf_gate`` arm wiring.

CPU-only, synthetic posteriors -- no model, no GPU, no repo data needed
(experiments-tree imports are guarded with skips).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from jepa_bias.integration.dyn_vocab import (
    DVPA_CONF_FLOOR,
    dvpa_calibrate_log_tau,
    dvpa_fire_mask,
    dvpa_injected_lists,
    dvpa_length_adjusted,
    dvpa_path_confidences,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Synthetic vocab: 0 = blank, 1 = 'A', 2 = 'B', 3 = 'C'.
_PROBS = np.array([
    [0.10, 0.80, 0.05, 0.05],   # t0: 'A' strong
    [0.60, 0.20, 0.10, 0.10],   # t1: blank
    [0.20, 0.05, 0.70, 0.05],   # t2: 'B' strong
])


def _logp(probs: np.ndarray) -> np.ndarray:
    """Rows are already posterior probabilities -> log-posteriors."""
    return np.log(probs)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return x - m - np.log(e.sum(-1, keepdims=True))


def _import_experiments(mod: str):
    exp = str(REPO_ROOT / "experiments")
    if exp not in sys.path:
        sys.path.insert(0, exp)
    try:
        return __import__(mod)
    except Exception:
        return None


# ---------- §2.3 path confidence ----------

def test_planted_path_confidence_exact():
    """Best path A@t0 -> blank@t1 -> B@t2 has probability 0.8*0.6*0.7."""
    logp = _logp(_PROBS)
    conf = dvpa_path_confidences(logp, np.array([[1, 2]]),
                                 np.array([2]), blank_id=0)
    assert conf.shape == (1,)
    assert float(conf[0]) == pytest.approx(np.log(0.8 * 0.6 * 0.7), abs=1e-9)


def test_present_phrase_outscores_absent_variants():
    """The planted phrase 'AB' must beat alternative bigrams on the same
    posteriors (phrase-level discrimination, §2.3 confidence)."""
    logp = _logp(_PROBS)
    char_ids = np.array([[1, 2], [1, 3], [2, 3]])  # AB, AC, BC
    conf = dvpa_path_confidences(logp, char_ids, np.array([2, 2, 2]), 0)
    assert conf[0] > conf[1]
    assert conf[0] > conf[2]


def test_adjacent_identical_chars_require_blank():
    """CTC collapse rule: 'AA' needs a blank between the two emissions."""
    probs = np.array([
        [0.05, 0.90, 0.025, 0.025],  # t0: A
        [0.90, 0.05, 0.025, 0.025],  # t1: blank
        [0.05, 0.90, 0.025, 0.025],  # t2: A
    ])
    logp = _logp(probs)
    conf = dvpa_path_confidences(logp, np.array([[1, 1]]),
                                 np.array([2]), blank_id=0)
    assert float(conf[0]) == pytest.approx(np.log(0.9 ** 3), abs=1e-9)


def test_too_few_frames_floors():
    """'AA' in 2 frames is unalignable (E->E blocked) -> score floor."""
    probs = np.array([
        [0.05, 0.90, 0.025, 0.025],
        [0.05, 0.90, 0.025, 0.025],
    ])
    logp = _logp(probs)
    conf = dvpa_path_confidences(logp, np.array([[1, 1]]),
                                 np.array([2]), blank_id=0)
    assert float(conf[0]) == pytest.approx(DVPA_CONF_FLOOR, abs=1e-3)


def test_empty_inputs():
    logp = _log_softmax(np.random.default_rng(0).normal(size=(5, 4)))
    conf = dvpa_path_confidences(
        logp, np.zeros((0, 3), dtype=np.int64),
        np.zeros(0, dtype=np.int64), 0)
    assert conf.shape == (0,)


def test_viterbi_matches_ws2_arms_reference():
    """The src-side DVPA scorer must agree with the frozen CTC-WS
    reference (experiments/ws2_arms.py::ctc_alignment_scores) on random
    inputs -- guards recurrence drift between the two homes."""
    ws2 = _import_experiments("ws2_arms")
    if ws2 is None:
        pytest.skip("experiments tree not importable in this env")
    rng = np.random.default_rng(3)
    T, V, n = 30, 12, 8
    logp = _log_softmax(rng.normal(size=(T, V)) * 2.0)
    char_ids = np.zeros((n, 6), dtype=np.int64)
    lens = np.zeros(n, dtype=np.int64)
    for i in range(n):
        L = int(rng.integers(1, 6))
        lens[i] = L
        char_ids[i, :L] = rng.integers(1, V, size=L)
    a = dvpa_path_confidences(logp, char_ids, lens, 0)
    b = ws2.ctc_alignment_scores(logp, char_ids, lens, 0)
    assert np.allclose(a, b, atol=1e-9)


# ---------- §2.3 length-scaled threshold ----------

def test_length_adjusted_statistic():
    logconf = np.array([np.log(0.336), DVPA_CONF_FLOOR])
    lengths = np.array([3.0, 5.0])
    s = dvpa_length_adjusted(logconf, lengths)
    assert float(s[0]) == pytest.approx(np.log(0.336) - np.log(3.0),
                                        abs=1e-12)
    assert float(s[1]) == pytest.approx(DVPA_CONF_FLOOR - np.log(5.0),
                                        abs=1e-6)
    with pytest.raises(ValueError):
        dvpa_length_adjusted(np.array([1.0, 2.0]), np.array([2]))
    with pytest.raises(ValueError):
        dvpa_length_adjusted(np.array([1.0]), np.array([0]))


def test_paper_rule_equivalence_prob_vs_log_space():
    """§2.3: fire iff P(path) > k_i * tau  <=>  logconf - log(k_i) >
    log(tau). The log-space implementation must be decision-equivalent."""
    rng = np.random.default_rng(1)
    logconf = rng.uniform(-12.0, -1.0, size=500)
    lengths = rng.integers(1, 9, size=500).astype(np.float64)
    tau = 1e-4
    prob_fire = np.exp(logconf) > lengths * tau
    log_fire = dvpa_fire_mask(dvpa_length_adjusted(logconf, lengths),
                              np.log(tau))
    assert np.array_equal(prob_fire, log_fire)


def test_fire_mask_strict_inequality():
    """§2.3 wording: 'surpasses' = strict >."""
    stat = np.array([5.0, 4.0, 3.0])
    assert dvpa_fire_mask(stat, 4.0).tolist() == [True, False, False]


# ---------- calibration ----------

def test_calibrate_log_tau_hits_target_fpr():
    rng = np.random.default_rng(2)
    pool = rng.normal(size=20000)
    log_tau = dvpa_calibrate_log_tau(pool, 0.01)
    fresh = rng.normal(size=20000)
    rate = float(dvpa_fire_mask(fresh, log_tau).mean())
    assert 0.004 < rate < 0.02


def test_calibrate_edges():
    with pytest.raises(ValueError):
        dvpa_calibrate_log_tau(np.zeros(0), 0.01)
    with pytest.raises(ValueError):
        dvpa_calibrate_log_tau(np.zeros(10), 0.0)
    with pytest.raises(ValueError):
        dvpa_calibrate_log_tau(np.zeros(10), 1.0)
    # all-floor pool: quantile lands on the floor; strict > fires nothing
    floors = np.full(50, DVPA_CONF_FLOOR)
    log_tau = dvpa_calibrate_log_tau(floors, 0.01)
    assert not dvpa_fire_mask(floors, log_tau).any()


def test_injected_lists_filter_and_alignment():
    bias = [["ab", "cde", "fghij"], ["xy"]]
    stats = [np.array([10.0, DVPA_CONF_FLOOR, 5.0]), np.array([-20.0])]
    assert dvpa_injected_lists(bias, stats, 6.0) == [["ab"], []]
    with pytest.raises(ValueError):
        dvpa_injected_lists(bias, [stats[0]], 6.0)  # item count
    with pytest.raises(ValueError):
        dvpa_injected_lists(bias, [np.array([1.0]), stats[1]], 6.0)  # row len


# ---------- arm wiring (registry / conditions / runner) ----------

def test_arm_wiring_constants():
    ws2 = _import_experiments("ws2_arms")
    if ws2 is None:
        pytest.skip("experiments tree not importable in this env")
    assert ws2.ARMS_DVPA == ("dvpa_conf_gate",)
    assert ws2.DVPA_HYB_PATH.name == "dvpa_hybrid.json"
    # frozen Tier-1 keys untouched
    assert "dvpa_conf_gate" not in ws2.ARMS_WS2


def test_display_name_registered():
    v2 = _import_experiments("run_v2_core")
    if v2 is None:
        pytest.skip("run_v2_core not importable in this env")
    assert "dvpa_conf_gate" in v2.ARM_DISPLAY_NAMES
    assert "DVPA" in v2.ARM_DISPLAY_NAMES["dvpa_conf_gate"]


def test_runner_stages_registered():
    rws = _import_experiments("run_ws2_sota")
    if rws is None:
        pytest.skip("run_ws2_sota not importable in this env")
    assert "dvpa" in rws.STAGES and "dvpa_e2e" in rws.STAGES
    assert callable(rws.stage_dvpa) and callable(rws.stage_dvpa_e2e)


def test_registry_venue_confirmed():
    from jepa_bias.benchmarks.registry import BASELINES, validate_registry
    entry = next(b for b in BASELINES if "Dyn Vocab" in b.name)
    assert entry.venue == "Interspeech 2025"
    assert entry.url is not None and "lin25g_interspeech" in entry.url
    assert "2505.23077" in entry.notes
    assert "⚠" in (entry.reported or "")
    assert validate_registry() == []


def test_conditions_profile_citation():
    cfg = REPO_ROOT / "configs" / "experiment_conditions.yaml"
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    prof = data["profiles"]["dyn_vocab"]
    assert "Interspeech 2025" in prof["source"]
    assert "2505.23077" in prof["source"]
    assert prof["pending_verification"] == []
    assert prof["seeds_min"] >= 3
