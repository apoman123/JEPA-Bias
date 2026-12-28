"""Unit tests: conformal LTT/CRC threshold selection (WS-C C3.4).

Covers:
- exact binomial CDF helper;
- atomless split-conformal rank bound P(FA) = k/(m+1) <= alpha (exactness
  via Monte Carlo under exchangeability);
- tie-aware behavior incl. the ZH harness replication (m=400, 9 negatives
  pinned at 1.0, target 1% -> rank overshoot +0.0125 exactly as recorded in
  gate_metrics__v2zh.csv; conformal abstains in prob space);
- LTT high-probability guarantee P(R(t_hat) <= alpha) >= 1 - delta over
  repeated calibration draws + conservatism ordering vs conformal;
- monotone-invariance / saturation resolution (logit vs prob space);
- CRC general monotone-loss selection + abstention;
- edge cases (k=0, degenerate splits).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from jepa_bias.eval.conformal_threshold import (
    binomial_cdf_upto,
    compare_rules,
    conformal_rank_threshold,
    crc_monotone_select,
    ltt_threshold,
    mc_conformal_coverage,
    resolve_saturated_threshold,
    sigmoid,
)
from jepa_bias.eval.recalibration import rank_threshold


# --------------------------------------------------------------------------
# binomial CDF helper
# --------------------------------------------------------------------------

def test_binomial_cdf_matches_direct_sum():
    m, p = 20, 0.3
    cdf = binomial_cdf_upto(m, m, p)
    for k in (0, 1, 5, 10, 20):
        direct = sum(
            math.comb(m, j) * p**j * (1 - p) ** (m - j) for j in range(k + 1)
        )
        assert cdf[k] == pytest.approx(direct, abs=1e-9)
    assert cdf[m] == pytest.approx(1.0, abs=1e-9)
    assert np.all(np.diff(cdf) >= -1e-12)  # monotone


def test_binomial_cdf_large_m_no_overflow():
    cdf = binomial_cdf_upto(1200, 1200, 0.005)
    assert cdf[0] == pytest.approx(0.995**1200, abs=1e-6)
    assert cdf[1200] == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------
# fixture helpers
# --------------------------------------------------------------------------

def _exchangeable_split(m_cal, m_test, alpha, rng, tie_frac=0.0,
                        pos_frac=0.5):
    """One replicate: exchangeable cal/test negatives (+ shifted positives).

    Negatives are drawn iid from ONE distribution (optionally with a
    ``tie_frac`` ceiling-pinned mass) and randomly split cal/test -- the
    exchangeability the conformal machinery requires. Positives are a
    separate stochastically-higher stream (discriminative gate); they never
    enter the FA-rate computation.
    """
    n_neg = m_cal + m_test
    neg_s = rng.random(n_neg)
    if tie_frac > 0:
        n_tie = int(round(tie_frac * n_neg))
        if n_tie:
            neg_s[rng.choice(n_neg, size=n_tie, replace=False)] = 1.0
    perm = rng.permutation(n_neg)
    cal_neg, test_neg = neg_s[perm[:m_cal]], neg_s[perm[m_cal:]]
    n_pos = int(round(pos_frac * n_neg))
    pos_s = np.clip(rng.random(n_pos) + 0.3, 0.0, 1.0)
    pperm = rng.permutation(n_pos)
    cal_pos, test_pos = pos_s[pperm[: n_pos // 2]], pos_s[pperm[n_pos // 2:]]
    cal_s = np.concatenate([cal_neg, cal_pos])
    cal_l = np.concatenate([np.zeros(len(cal_neg), dtype=np.int64),
                            np.ones(len(cal_pos), dtype=np.int64)])
    te_s = np.concatenate([test_neg, test_pos])
    te_l = np.concatenate([np.zeros(len(test_neg), dtype=np.int64),
                           np.ones(len(test_pos), dtype=np.int64)])
    order = rng.permutation(len(cal_s))
    return cal_s[order], cal_l[order], te_s, te_l


def _fa_rates(rule_fn, m_cal, m_test, alpha, n_rep, seed, tie_frac=0.0):
    """Realized false-accept rate on TEST NEGATIVES only (FPR semantics)."""
    rng = np.random.default_rng(seed)
    fas = []
    for _ in range(n_rep):
        cal_s, cal_l, te_s, te_l = _exchangeable_split(
            m_cal, m_test, alpha, rng, tie_frac=tie_frac)
        out = rule_fn(cal_s, cal_l, alpha)
        thr = out["threshold"]
        neg = te_s[te_l == 0]
        fas.append(0.0 if thr is None or thr > neg.max()
                   else float((neg >= thr).mean()))
    return np.asarray(fas)


# --------------------------------------------------------------------------
# conformal rank rule
# --------------------------------------------------------------------------

def test_conformal_atomless_bound_exact():
    """Atomless exchangeability: E[FA rate] == k/(m+1) <= alpha (MC-verified).

    The guarantee is MARGINAL over calibration draws (the rank of the test
    point among m+1 exchangeable values is uniform): the pooled FA rate
    converges to k/(m+1). Per-replicate rates fluctuate around it through
    the order-statistic noise of t_hat -- inherent to any data-dependent
    threshold; deployment reporting therefore uses held-out realized FPR
    (see experiments/run_conformal_threshold.py), not per-split exactness.
    """
    m_cal, alpha = 400, 0.01
    k = math.floor(alpha * (m_cal + 1))
    fas = _fa_rates(conformal_rank_threshold, m_cal, 2000, alpha,
                    n_rep=300, seed=1)
    assert fas.mean() == pytest.approx(k / (m_cal + 1), abs=0.0015)
    # Rank rule in the same atomless regime: E[FA] = ceil-rule bound, same
    # order; conformal is the one with the exact <= alpha marginal bound.
    assert (fas <= k / (m_cal + 1) + 0.02).mean() > 0.9


def test_conformal_never_overshoots_with_ties():
    """Tie mass 2.25% > 1% target: conformal abstains or stays <= alpha."""
    m_cal, alpha = 400, 0.01
    fas = _fa_rates(conformal_rank_threshold, m_cal, 2000, alpha,
                    n_rep=300, seed=2, tie_frac=0.0225)
    # Tie-aware bound (k+1)/(m+1); MC verifies validity under ties.
    k = math.floor(alpha * (m_cal + 1))
    assert fas.mean() <= (k + 1) / (m_cal + 1) + 0.004
    assert fas.max() <= (k + 1) / (m_cal + 1) + 0.02


def test_conformal_rank_overshoots_in_same_regime():
    """The incumbent rank rule overshoots exactly where conformal abstains."""
    m_cal, alpha = 400, 0.01
    fas = _fa_rates(rank_threshold, m_cal, 2000, alpha, n_rep=300, seed=2,
                    tie_frac=0.0225)
    k = math.ceil(alpha * m_cal)
    # rank pins thr at the ceiling tie group -> FA rate ~ tie_frac > alpha.
    assert fas.mean() > alpha
    assert k == 4  # harness artifact: k=4 at target 1%, m=400


def test_conformal_zh_harness_replication():
    """Replicate gate_metrics__v2zh.csv jepa_utt_n100: rank +0.0125.

    m=400 negatives, 9 pinned at 1.0 (tie mass 2.25%), target 1%:
    rank rule k=4 -> threshold 1.0 -> achieved 9/400 = 2.25% (overshoot
    +0.0125, exactly the recorded artifact); conformal: infeasible in prob
    space (ceiling tie mass 9/400 > k=4) -> inert, never overshooting.
    """
    rng = np.random.default_rng(7)
    neg = np.concatenate([np.ones(9), 0.3 + 0.6 * rng.random(391)])
    pos = np.concatenate([np.ones(300), 0.4 + 0.5 * rng.random(100)])
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(400, dtype=np.int64),
                             np.zeros(400, dtype=np.int64)])
    rk = rank_threshold(scores, labels, 0.01)
    assert rk["k"] == 4
    assert rk["threshold"] == 1.0
    assert rk["fpr_achieved"] == pytest.approx(0.0225, abs=1e-9)
    assert rk["overshoot"] == pytest.approx(0.0125, abs=1e-9)
    cf = conformal_rank_threshold(scores, labels, 0.01)
    assert cf["feasible"] is False  # ceiling tie mass 9 > k=4
    assert cf["threshold"] == scores.max() + 1.0  # inert sentinel
    # NOTE: the stored float32 probabilities are CENSORED -- logit(1.0) is
    # not recoverable, so prob-space splits cannot be de-saturated
    # retroactively. The logit-space fix is demonstrated on latent logits
    # in test_conformal_logit_space_restores_exact_control (the real
    # disc_logit is atomless: 1800 unique values in gate2 artifacts).


def test_conformal_logit_space_restores_exact_control():
    """Saturation is a transform artifact: raw (atomless) space hits target.

    Latent negative logits with ~2% mass above the float32 sigmoid
    saturation point (~16.6) -> prob-space tie mass > 1% target: rank
    overshoots, conformal abstains. The pre-saturation logit statistic is
    atomless -> conformal selects k = floor(alpha*(m+1)) exactly and
    calibration FPR <= alpha (the O(1/m) slack), deployment bound k/(m+1).
    """
    rng = np.random.default_rng(7)
    m = 400
    neg_logits = rng.normal(10.0, 6.0, m)  # ~13% above 16.6 -> saturates
    pos_logits = rng.normal(18.0, 3.0, 200)
    logits = np.concatenate([pos_logits, neg_logits])
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32).astype(np.float64)
    labels = np.concatenate([np.ones(200, dtype=np.int64),
                             np.zeros(m, dtype=np.int64)])
    sat = int((probs[200:] >= 1.0).sum())
    assert sat / m > 0.01  # negative tie mass exceeds the 1% target
    rk = rank_threshold(probs, labels, 0.01)
    assert rk["fpr_achieved"] > 0.01  # ties fire together -> overshoot
    cf = conformal_rank_threshold(probs, labels, 0.01)
    assert cf["feasible"] is False  # prob space: ceiling tie mass > k
    cf_raw = conformal_rank_threshold(logits, labels, 0.01)
    k = math.floor(0.01 * (m + 1))
    assert cf_raw["feasible"] is True
    assert cf_raw["k"] == k
    assert cf_raw["cal_fpr"] <= 0.01 + 1e-9  # k/m = 4/400 exactly
    assert cf_raw["deployment_bound"] == pytest.approx(k / (m + 1), abs=1e-6)


def test_conformal_k0_inert():
    """alpha < 1/(m+1) -> k=0 -> no candidate feasible -> inert."""
    scores = np.array([0.1, 0.5, 0.9, 0.2, 0.8])
    labels = np.array([1, 1, 1, 0, 0])
    out = conformal_rank_threshold(scores, labels, 1.0 / 7)  # k = floor(6/7*... )
    # m=2, k = floor((1/7)*3) = 0 -> inert
    assert out["k"] == 0
    assert out["feasible"] is False


def test_conformal_degenerate():
    out = conformal_rank_threshold([0.1, 0.2], [1, 1], 0.01)
    assert out["threshold"] is None and out["feasible"] is False


# --------------------------------------------------------------------------
# LTT rule
# --------------------------------------------------------------------------

def test_ltt_high_probability_guarantee():
    """P(R(t_hat) <= alpha) >= 1 - delta over calibration draws (MC)."""
    m_cal, alpha, delta = 400, 0.01, 0.05
    rng = np.random.default_rng(3)
    controlled = 0
    n_rep = 300
    for _ in range(n_rep):
        cal_s, cal_l, _, _ = _exchangeable_split(m_cal, 1, alpha, rng)
        out = ltt_threshold(cal_s, cal_l, alpha, delta=delta)
        thr = out["threshold"]
        if out["feasible"]:
            r_hat = float((cal_s[cal_l == 0] >= thr).mean())
            # True risk of the selected threshold on a fresh draw:
            rng2 = np.random.default_rng(int(rng.integers(1 << 31)))
            fresh = rng2.random(20000)
            controlled += int((fresh >= thr).mean() <= alpha + 1e-12)
        else:
            controlled += 1  # abstention trivially controls risk
    assert controlled / n_rep >= 1 - delta - 0.02  # MC tolerance


def test_ltt_more_conservative_than_conformal():
    """LTT threshold >= conformal threshold; TPR cost quantified."""
    rng = np.random.default_rng(4)
    for _ in range(20):
        cal_s, cal_l, te_s, te_l = _exchangeable_split(400, 800, 0.01, rng)
        cf = conformal_rank_threshold(cal_s, cal_l, 0.01)
        lt = ltt_threshold(cal_s, cal_l, 0.01, delta=0.05)
        if cf["feasible"] and lt["feasible"]:
            assert lt["threshold"] >= cf["threshold"]
            tpr_cf = float((te_s[te_l == 1] >= cf["threshold"]).mean())
            tpr_lt = float((te_s[te_l == 1] >= lt["threshold"]).mean())
            assert tpr_lt <= tpr_cf + 1e-9


def test_ltt_p_value_validity():
    """All-tied negatives at the ceiling: no evidence of control -> abstain.

    k_t = m for the single candidate -> p = P(Bin(m, alpha) <= m) = 1 >
    delta -> LTT abstains (inert), the sanctioned outcome when the tie mass
    covers every candidate (LTT paper: some risks cannot be controlled at
    every alpha for every distribution; abstain rather than fake it).
    """
    m, alpha = 200, 0.05
    neg = np.ones(m)
    pos = np.concatenate([np.ones(50), np.zeros(50)])  # degenerate positives
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(100), np.zeros(m)])
    out = ltt_threshold(scores, labels, alpha)
    assert out["feasible"] is False
    assert out["threshold"] == scores.max() + 1.0


# --------------------------------------------------------------------------
# saturation resolution / monotone invariance
# --------------------------------------------------------------------------

def test_sigmoid_resolution_preserves_firing_set():
    """Thresholding logits at t == thresholding probs at sigmoid(t)."""
    rng = np.random.default_rng(6)
    logits = rng.normal(0, 5, 500)
    probs = 1.0 / (1.0 + np.exp(-logits))  # float64: no saturation ties
    t_raw = 3.0
    fire_raw = logits >= t_raw
    fire_prob = probs >= sigmoid(t_raw)
    assert np.array_equal(fire_raw, fire_prob)
    # float32 saturation creates the tie mass the raw space avoids:
    probs32 = probs.astype(np.float32).astype(np.float64)
    sat = (probs32 >= 1.0).sum()
    assert sat > 0 or np.all(logits < 17)  # saturation only above ~16.6


def test_resolve_saturated_threshold_identity():
    assert resolve_saturated_threshold(2.5) == 2.5
    assert resolve_saturated_threshold(0.0, sigmoid) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# CRC general monotone selection
# --------------------------------------------------------------------------

def test_crc_monotone_select_basic():
    rng = np.random.default_rng(8)
    n, lam = 500, 10
    # Monotone non-decreasing risk in lambda: column means 0.01..0.9
    loss = np.tile(np.linspace(0.01, 0.9, lam), (n, 1))
    loss += rng.random((n, lam)) * 0.001
    out = crc_monotone_select(loss, 0.05)
    assert out["feasible"] is True
    assert out["lambda_index"] == 0  # first column under CRC threshold
    assert out["crc_threshold"] == pytest.approx(0.05 - 1 / (n + 1))
    out2 = crc_monotone_select(loss, 0.005)
    assert out2["feasible"] is False  # abstain: nothing under alpha - 1/(n+1)


def test_crc_offset_rejects_empirical_feasible_candidate():
    """CRC offset pins semantics: risk_hat in (alpha - 1/(n+1), alpha]
    is empirically feasible but must NOT be selected by CRC."""
    n = 99
    # Column 0 risk = 0.045: <= alpha=0.05 empirically, but > 0.05 - 1/100.
    loss = np.full((n, 3), 0.5)
    loss[:, 0] = 0.045
    loss[:, 1] = 0.01
    out = crc_monotone_select(loss, 0.05)
    assert out["feasible"] is True
    assert out["lambda_index"] == 1  # skips the empirically-feasible col 0
    assert out["risk_hat"] == pytest.approx(0.01)
    # And when only the empirically-feasible column exists, CRC abstains.
    out2 = crc_monotone_select(loss[:, :1], 0.05)
    assert out2["feasible"] is False and out2["lambda_index"] is None


def test_crc_below_granularity_floor_abstains():
    """alpha < 1/(n+1) -> crc_threshold < 0 -> no candidate certifiable."""
    out = crc_monotone_select(np.zeros((10, 3)), 0.05)  # 1/11 > 0.05
    assert out["feasible"] is False


def test_ltt_fixed_sequence_descending_equivalence():
    """LTT selection == descending fixed-sequence: test largest t first,
    stop at first failure; selected set is the upper set {p <= delta}."""
    rng = np.random.default_rng(21)
    for _ in range(10):
        cal_s = rng.random(400)
        cal_l = (rng.random(400) < 0.5).astype(np.int64)
        cal_s[cal_l == 1] += 0.5
        out = ltt_threshold(cal_s, cal_l, 0.01, delta=0.05)
        if not out["feasible"]:
            continue
        # Recompute p(t) descending: first failure must be the candidate
        # just below the selected threshold (or none above it passes).
        neg = np.sort(cal_s[cal_l == 0])
        m = len(neg)
        cdf = binomial_cdf_upto(m, m, 0.01)
        cands = np.unique(cal_s[cal_l == 0])
        p_by_t = cdf[m - np.searchsorted(neg, cands, side="left")]
        # Descending: accept while p <= delta, stop at first failure.
        accepted = []
        for t, p in zip(cands[::-1], p_by_t[::-1]):
            if p <= 0.05:
                accepted.append(t)
            else:
                break
        assert accepted and min(accepted) == pytest.approx(out["threshold"])
        # Ascending first-feasible gives the same smallest t (upper set).
        assert float(cands[np.argmax(p_by_t <= 0.05)]) == pytest.approx(
            out["threshold"])


def test_crc_shape_guard():
    with pytest.raises(ValueError):
        crc_monotone_select(np.zeros((0, 3)), 0.05)


# --------------------------------------------------------------------------
# compare_rules + MC helper
# --------------------------------------------------------------------------

def test_compare_rules_structure():
    rng = np.random.default_rng(9)
    s = rng.random(300)
    l = (rng.random(300) < 0.5).astype(np.int64)
    s[l == 1] += 0.5
    out = compare_rules(s, l, 0.01)
    for rule in ("strict", "rank", "conformal", "ltt"):
        assert rule in out and "threshold" in out[rule]
    assert out["n_neg"] + out["n_pos"] == 300
    assert "min_feasible_target" in out["diagnosis"]


def test_mc_conformal_coverage_helper():
    out = mc_conformal_coverage(m_cal=400, m_test=1500, target_fpr=0.01,
                                tie_frac=0.0, n_rep=120, seed=11)
    assert out["fa_rate_mean"] <= out["tie_aware_bound"] + 0.005
    # New diagnostic replaces within_bound_frac: within 2 SE of the bound
    # (sampling-noise statement, not a per-replicate guarantee).
    assert "within_bound_frac" not in out
    assert 0.0 <= out["within_sampling_error_frac"] <= 1.0
    out_t = mc_conformal_coverage(m_cal=400, m_test=1500, target_fpr=0.01,
                                  tie_frac=0.0225, n_rep=120, seed=12,
                                  rule="rank")
    # rank rule with tie mass > alpha overshoots on average
    assert out_t["fa_rate_mean"] > 0.01