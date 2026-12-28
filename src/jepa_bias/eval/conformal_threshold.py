"""Distribution-free (conformal) threshold selection for the verification gate.

WS-C C3.4 (pivot plan §5): LTT/CRC-style threshold selection on the gate
score arrays, giving the paper's "guarantee" language distribution-free
backing (docs/NOVELTY_VERIFICATION.md §7.2 recommendation (a)).

Citations (author lists verified against arXiv metadata, 2026-12-28):

- **LTT** -- Angelopoulos, Bates, Candès, Jordan, Lei, "Learn then Test:
  Calibrating Predictive Algorithms to Achieve Risk Control",
  arXiv:2110.01052. Theorem 1: for null hypotheses ``H_j : R(lambda_j) >
  alpha`` with finite-sample valid p-values, any FWER-controlling selection
  yields ``P(sup_{lambda in Lambda_hat} R(lambda) <= alpha) >= 1 - delta``.
  For a monotone risk the paper notes multiplicity correction can be
  dispensed with via fixed-sequence testing; since ``k_t`` (and hence the
  p-value) is monotone in the threshold here, the selected upper set
  ``{t : p(t) <= delta}`` equals the valid fixed-sequence outcome when
  hypotheses are tested in *descending* t (easiest / most conservative
  first, stopping at the first failure) -- the ascending scan below picks
  the same smallest feasible t, but the justification is the descending
  fixed-sequence order, not the ascending scan (default); a Bonferroni
  variant is available (``bonferroni=True``) but is provably powerless on
  fine candidate grids.
  NOTE: the task memo cited "Lei et al. 2013" -- Lihua Lei is a co-author
  of the verified LTT reference above; no 2013 Lei LTT paper was found.
- **CRC** -- Angelopoulos, Bates, Fisch, Lei, Schuster, "Conformal Risk
  Control", arXiv:2208.02814 (2022): conformal prediction extended to the
  expected value of any MONOTONE loss, distribution-free, guarantees tight
  up to O(1/n). NOTE: the task memo cited "Cohen et al. 2022" -- the
  verified author list is above; "Cohen et al." does not match arXiv
  2208.02814 metadata.

Exchangeability assumption (required by all of the above): the calibration
gate items and the deployment gate items must be EXCHANGEABLE -- drawn from
the same distribution of (audio, hotword) pairs, i.e. the same score
distribution for positives and for negatives. In this repo's protocol the
calibration split (harness ``cal_items`` / gate2 calib half) and the
deployment split are disjoint item sets from the same pools/voices; the
cross-TTS slices (gate2 ``cross_tts`` flags, harness cross-voice holdouts)
are the stress test of this assumption -- report slice-level FA rates
alongside the pooled guarantee (a voice shift breaks exchangeability and
the guarantee is conditional on it holding).

Setup and rules
---------------
Scores ``s`` (higher = more present), labels ``l`` (1 = hotword truly
present), calibration negatives ``m = #{l == 0}``, target FPR ``alpha``.
Loss per calibration negative: ``L_i(t) = 1[s_i >= t]`` (false accept);
risk ``R(t) = E[L] = FPR(t)`` is non-increasing in ``t`` (monotone, so the
CRC/LTT monotone-risk machinery applies). Candidate thresholds
``Lambda`` = unique negative scores.

- ``strict`` (EXISTING rule, :func:`jepa_bias.eval.recalibration.strict_threshold`
  / ``pivot_protocol.threshold_at_fpr``): smallest candidate ``t`` with
  empirical FPR ``<= alpha``. Atomless deployment bound (exact, rank
  argument): ``P(FA_new) = floor(alpha*m)/(m+1) <= alpha``. Infeasible
  (inert sentinel) when the ceiling tie mass exceeds ``alpha``.
- ``rank`` (EXISTING ceiling-aware fallback,
  :func:`jepa_bias.eval.recalibration.rank_threshold`): ``k = ceil(alpha*m)``,
  threshold at the k-th highest calibration negative; ties fire together, so
  the achieved FPR can exceed ``alpha`` by up to the tie mass (reported,
  never hidden). Observed cases: ZH harness ``jepa_utt_n100`` overshoot
  +0.0125 (tie mass 2.25% > 1% target, v2zh) and +0.025 (wsdS1).
- ``conformal`` (NEW, split-conformal rank rule): ``k = floor(alpha*(m+1))``,
  threshold = the smallest feasible candidate ``t`` with
  ``#{neg >= t} <= k`` (the max-TPR candidate; the feasible set is an
  upper set in t) (tie-
  aware: the whole tie group is excluded when it straddles k). Calibration
  FPR ``<= k/m <= alpha + alpha/m`` (the O(1/m) CRC-style slack); deployment
  bound: EXACT ``P(FA_new) = k/(m+1) <= alpha`` in the atomless case (rank
  of the exchangeable test point among m+1 is uniform); tie-aware
  ``(k+1)/(m+1)`` verified by Monte Carlo (:func:`mc_conformal_coverage`)
  and by the randomized (jittered) variant, which is exact because iid
  continuous jitter preserves exchangeability and restores atomlessness.
  Infeasible -> inert (conservative), never overshooting.
- ``ltt`` (NEW, Learn-then-Test with exact binomial p-values): for each
  candidate ``t``, ``p(t) = P(Bin(m, alpha) <= k_t)`` is a valid p-value for
  ``H_t : R(t) >= alpha`` (one-sided exact binomial test; the test rejects
  for small ``k_t``, whose size over ``{p >= alpha}`` is maximized at
  ``p = alpha``). Bonferroni over the finite candidate set: ``t_hat`` =
  smallest ``t`` with ``p(t) <= delta/|Lambda|``. Guarantee (LTT Thm 1):
  ``P(R(t_hat) <= alpha) >= 1 - delta`` over calibration draws. Most
  conservative of the four; the TPR cost vs ``conformal`` is the price of
  the high-probability (instead of expectation/exact-rank) guarantee.

Saturation resolution (the tie-mass fix)
----------------------------------------
The production gate statistic ``disc_prob = sigmoid(disc_logit)`` saturates
to 1.0 in float32 for logits >= ~16.6: word-level tie mass 22% (gate2
verifier_p1_improved: 265/1200 negatives at 1.0) and utt-max tie mass 2.25%
(ZH harness). The tie mass is an artifact of the monotone transform, NOT of
the underlying evidence: ``disc_logit`` is atomless (1800 unique values).
Threshold selection is invariant under strictly monotone reparametrization,
so resolving the threshold in the PRE-saturation statistic restores exact
rank control (calibration FPR = k/m exactly; atomless deployment bound
k/(m+1)). :func:`resolve_saturated_threshold` maps a raw-space threshold
back to the saturated statistic's decision boundary. The harness should
store/threshold logits (wiring recommendation in
docs/WSB_PLAN_REMAINING_NOTES.md §C3.4); stored float32 probabilities are
censored and cannot be inverted exactly.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from jepa_bias.eval.recalibration import (
    ceiling_tie_mass,
    rank_threshold,
    strict_feasibility,
    strict_threshold,
)


def _as_arrays(scores: Sequence[float], labels: Sequence[int]):
    return (
        np.asarray(scores, dtype=np.float64).ravel(),
        np.asarray(labels, dtype=np.int64).ravel(),
    )


_CDF_CACHE: dict[tuple, np.ndarray] = {}


def binomial_cdf_upto(k_max: int, m: int, p: float) -> np.ndarray:
    """Exact binomial CDF ``P(Bin(m, p) <= k)`` for k = 0..k_max (log-space).

    Built by accumulating pmf terms in log space (no scipy dependency, no
    overflow for m up to ~1e5). Used for the LTT exact p-values. Results
    are memoized on (k_max, m, p) -- the experiment scripts call this per
    threshold candidate across hundreds of splits.

    Args:
        k_max: Largest k to evaluate (clipped to m).
        m: Number of trials.
        p: Success probability.

    Returns:
        (k_max+1,) float64 array of CDF values.
    """
    k_max = int(min(max(k_max, 0), m))
    if m <= 0:
        return np.ones(k_max + 1)
    key = (k_max, m, float(p))
    hit = _CDF_CACHE.get(key)
    if hit is not None:
        return hit
    log_p = math.log(max(p, 1e-300))
    log_q = math.log(max(1.0 - p, 1e-300))
    # log C(m, j) via lgamma, accumulated incrementally.
    cdf = np.empty(k_max + 1, dtype=np.float64)
    log_term = m * log_q  # j = 0 term: C(m,0) p^0 q^m
    total = 0.0
    log_c = 0.0  # log C(m, j)
    for j in range(k_max + 1):
        if j > 0:
            log_c += math.log(m - j + 1) - math.log(j)
            log_term = log_c + j * log_p + (m - j) * log_q
        total += math.exp(log_term) if log_term > -700.0 else 0.0
        cdf[j] = min(total, 1.0)
    _CDF_CACHE[key] = cdf
    return cdf


def conformal_rank_threshold(scores: Sequence[float], labels: Sequence[int],
                             target_fpr: float) -> dict:
    """Split-conformal rank threshold for target-FPR control (NEW rule).

    ``k = floor(target_fpr * (m + 1))``; threshold = the smallest feasible
    candidate (negative) score ``t`` with ``#{neg >= t} <= k`` -- the
    max-TPR candidate (the feasible set is an upper set in t) -- tie-aware, so a tie
    group straddling k is excluded entirely. Infeasible (no candidate with
    ``k_t <= k``; includes the ceiling-tie-mass > alpha case) -> inert
    sentinel ``max+1`` with ``feasible=False`` (conservative, never
    overshooting).

    Guarantees (see module docstring): calibration FPR ``<= k/m``;
    deployment ``P(FA_new) <= k/(m+1) <= alpha`` exactly in the atomless
    case; tie-aware ``(k+1)/(m+1)`` MC-verified / exact under iid jitter.

    Args:
        scores: Calibration gate scores (higher = more present).
        labels: 0/1 labels (1 = present).
        target_fpr: Target false-accept rate in (0, 1).

    Returns:
        Dict with ``threshold``, ``k``, ``cal_fpr``, ``cal_tpr``,
        ``deployment_bound`` (k/(m+1)), ``tie_aware_bound`` ((k+1)/(m+1)),
        ``target_fpr``, ``n_neg``, ``tie_mass_frac``, ``feasible``,
        ``rule="conformal"``, ``overshoot`` (cal_fpr - target).
    """
    s, l = _as_arrays(scores, labels)
    neg = s[l == 0]
    pos = s[l == 1]
    m = int(neg.size)
    diag = ceiling_tie_mass(s, l)
    if m == 0 or pos.size == 0:
        return {
            "threshold": None, "k": None, "cal_fpr": None, "cal_tpr": None,
            "deployment_bound": None, "tie_aware_bound": None,
            "target_fpr": target_fpr, "n_neg": m,
            "tie_mass_frac": diag["tie_mass_frac"], "feasible": False,
            "rule": "conformal", "overshoot": None,
        }
    k = int(math.floor(target_fpr * (m + 1)))
    k = max(k, 0)
    cands = np.unique(neg)
    # Vectorized tie-aware counts: k_t = #{neg >= t} = m - searchsorted(left).
    neg_sorted = np.sort(neg)
    k_by_t = m - np.searchsorted(neg_sorted, cands, side="left")
    # k_t is non-increasing in t, so {t : k_t <= k} is an upper set; the
    # first feasible candidate in ascending order is the smallest one
    # (= maximal TPR). Tie-awareness is automatic: a tie group straddling k
    # fails k_t <= k at its value, pushing the threshold to the next
    # distinct score (whole group excluded).
    feas = k_by_t <= k
    if not feas.any():
        # Infeasible: even the largest candidate (the ceiling) carries tie
        # mass > k -- includes k=0 and the ceiling-tie-mass > alpha case.
        # Inert sentinel (same convention as strict_threshold).
        thr = float(s.max()) + 1.0
        return {
            "threshold": thr, "k": k, "cal_fpr": 0.0, "cal_tpr": 0.0,
            "deployment_bound": round(k / (m + 1), 6),
            "tie_aware_bound": round((k + 1) / (m + 1), 6),
            "target_fpr": target_fpr, "n_neg": m,
            "tie_mass_frac": diag["tie_mass_frac"], "feasible": False,
            "rule": "conformal", "overshoot": round(0.0 - target_fpr, 6),
        }
    chosen = float(cands[int(np.argmax(feas))])
    cal_fpr = float((neg >= chosen).mean())
    cal_tpr = float((pos >= chosen).mean())
    return {
        "threshold": chosen, "k": k,
        "cal_fpr": round(cal_fpr, 6), "cal_tpr": round(cal_tpr, 4),
        "deployment_bound": round(k / (m + 1), 6),
        "tie_aware_bound": round((k + 1) / (m + 1), 6),
        "target_fpr": target_fpr, "n_neg": m,
        "tie_mass_frac": diag["tie_mass_frac"], "feasible": True,
        "rule": "conformal", "overshoot": round(cal_fpr - target_fpr, 6),
    }


def ltt_threshold(scores: Sequence[float], labels: Sequence[int],
                  target_fpr: float, delta: float = 0.05,
                  bonferroni: bool = False) -> dict:
    """Learn-then-Test threshold with exact binomial p-values (NEW rule).

    For each candidate threshold ``t`` (unique negative scores), the
    one-sided exact-binomial p-value ``p(t) = P(Bin(m, alpha) <= k_t)`` is
    valid for ``H_t : R(t) >= alpha`` (the test rejects for small ``k_t``;
    its size over ``{R >= alpha}`` is maximized at ``R = alpha``).

    Selection: smallest ``t`` with ``p(t) <= delta``. Because ``k_t`` is
    non-increasing in ``t``, p-values are monotone in ``t`` and the
    selected set ``{t : p(t) <= delta}`` is an upper set. This equals the
    FIXED-SEQUENCE procedure of the LTT paper §2.3 ("the risk function
    may be nearly monotone ... we can dispense with multiplicity
    correction altogether if we sequentially test the hypotheses ...
    stopping upon the first acceptance") when hypotheses are tested in
    *descending* t -- easiest (most conservative, largest t) first, stop
    at the first failure; the ascending scan below picks the same
    smallest feasible t, but descending order is the valid justification.
    No Bonferroni division by default (Bonferroni over a fine candidate
    grid is provably powerless: even ``k_t = 0`` can fail
    ``delta/|Lambda|``).
    ``bonferroni=True`` gives the conservative union-bound variant
    (level ``delta/|Lambda|``). Guarantee (LTT Theorem 1):
    ``P(R(t_hat) <= alpha) >= 1 - delta`` over calibration draws; when no
    candidate passes, the gate is inert (``feasible=False``) --
    abstention is the LTT-sanctioned outcome (e.g., ceiling tie mass
    covering every candidate).

    Args:
        scores: Calibration gate scores.
        labels: 0/1 labels (1 = present).
        target_fpr: Target false-accept rate in (0, 1).
        delta: FWER level (default 0.05).
        bonferroni: Divide delta by |Lambda| (conservative variant).

    Returns:
        Dict with ``threshold``, ``k``, ``p_value``, ``cal_fpr``,
        ``cal_tpr``, ``delta``, ``n_candidates``, ``target_fpr``,
        ``n_neg``, ``feasible``, ``rule="ltt"``, ``overshoot``,
        ``procedure`` ("fixed_sequence" / "bonferroni").
    """
    s, l = _as_arrays(scores, labels)
    neg = s[l == 0]
    pos = s[l == 1]
    m = int(neg.size)
    if m == 0 or pos.size == 0 or not 0.0 < target_fpr < 1.0:
        return {
            "threshold": None, "k": None, "p_value": None, "cal_fpr": None,
            "cal_tpr": None, "delta": delta, "n_candidates": 0,
            "target_fpr": target_fpr, "n_neg": m, "feasible": False,
            "rule": "ltt", "overshoot": None,
        }
    cands = np.unique(neg)
    n_cand = int(cands.size)
    neg_sorted = np.sort(neg)
    k_by_t = m - np.searchsorted(neg_sorted, cands, side="left")
    cdf = binomial_cdf_upto(m, m, target_fpr)  # cdf[k] = P(Bin(m,alpha) <= k)
    level = (delta / n_cand) if bonferroni else delta
    procedure = "bonferroni" if bonferroni else "fixed_sequence"
    p_by_t = cdf[k_by_t]  # vectorized exact p-values, monotone in t
    feas = p_by_t <= level
    if not feas.any():
        return {
            "threshold": float(s.max()) + 1.0, "k": None, "p_value": None,
            "cal_fpr": 0.0, "cal_tpr": 0.0, "delta": delta,
            "n_candidates": n_cand, "target_fpr": target_fpr, "n_neg": m,
            "feasible": False, "rule": "ltt",
            "overshoot": round(0.0 - target_fpr, 6), "procedure": procedure,
        }
    j = int(np.argmax(feas))  # ascending: first feasible keeps TPR maximal
    chosen, chosen_p, chosen_k = float(cands[j]), float(p_by_t[j]), int(k_by_t[j])
    cal_fpr = float((neg >= chosen).mean())
    cal_tpr = float((pos >= chosen).mean())
    return {
        "threshold": chosen, "k": chosen_k, "p_value": round(chosen_p, 6),
        "cal_fpr": round(cal_fpr, 6), "cal_tpr": round(cal_tpr, 4),
        "delta": delta, "n_candidates": n_cand, "target_fpr": target_fpr,
        "n_neg": m, "feasible": True, "rule": "ltt",
        "overshoot": round(cal_fpr - target_fpr, 6), "procedure": procedure,
    }


def crc_monotone_select(loss_rows: np.ndarray, target_fpr: float) -> dict:
    """CRC selection for a monotone-increasing-in-lambda loss matrix.

    Implements the Conformal Risk Control (CRC) offset of Angelopoulos
    et al., arXiv:2208.02814: select the least conservative candidate
    whose *inflated* empirical risk clears alpha,

        ``lambda_hat = min{ j : R_hat(j) <= alpha - 1/(n+1) }``

    (equivalently ``(n+1) * R_hat(j) <= alpha*(n+1) - 1``; the
    ``1/(n+1)`` offset is the conformal correction that makes the
    expected-risk guarantee ``E[R(lambda_hat)] <= alpha + O(1/n)``
    hold, where the plain empirical rule ``R_hat(j) <= alpha`` does
    not). Interface: ``loss_rows[i, j]`` = loss of calibration point i
    at lambda candidate j, with ``R(lambda_j) = E[loss_rows[:, j]]``
    NON-DECREASING in j (caller's responsibility; the FPR-as-threshold
    setting is the mirrored convention -- see
    ``conformal_rank_threshold`` for the 0/1 false-accept
    specialization).

    Note: when ``alpha - 1/(n+1) < 0`` (alpha below the granularity
    floor) no candidate can be certified and the function abstains.

    Args:
        loss_rows: (n, L) float loss matrix, columns monotone non-decreasing
            in expectation.
        target_fpr: Risk tolerance alpha in (0, 1).

    Returns:
        Dict with ``lambda_index``, ``risk_hat``, ``target``, ``n``,
        ``feasible`` (False when no candidate clears the CRC-offset
        threshold -> LTT-style abstention), and ``crc_threshold``
        (``alpha - 1/(n+1)``).

    Raises:
        ValueError: On an empty matrix.
    """
    loss = np.asarray(loss_rows, dtype=np.float64)
    if loss.ndim != 2 or loss.shape[0] == 0 or loss.shape[1] == 0:
        raise ValueError("crc: loss_rows must be a non-empty (n, L) matrix")
    n, lam = loss.shape
    risk_hat = loss.mean(axis=0)
    crc_threshold = float(target_fpr) - 1.0 / (n + 1)
    feasible = np.nonzero(risk_hat <= crc_threshold)[0]
    if feasible.size == 0:
        return {
            "lambda_index": None, "risk_hat": None, "target": target_fpr,
            "n": n, "feasible": False, "crc_threshold": crc_threshold,
        }
    j = int(feasible[0])
    return {
        "lambda_index": j, "risk_hat": round(float(risk_hat[j]), 6),
        "target": target_fpr, "n": n, "feasible": True,
        "crc_threshold": crc_threshold,
    }


def resolve_saturated_threshold(raw_threshold: float,
                                saturating_fn=None) -> float:
    """Map a threshold from a pre-saturation statistic to the saturated one.

    ``disc_prob = sigmoid(disc_logit)`` is strictly monotone: thresholding
    the raw logit at ``t`` is equivalent to thresholding the probability at
    ``sigmoid(t)`` -- except that float32-saturated probabilities (== 1.0)
    cannot distinguish logits above ~16.6, which is exactly why prob-space
    selection develops tie mass. Selection therefore runs in RAW space; this
    helper reports the equivalent boundary in the saturated statistic so
    existing prob-space artifacts stay comparable.

    Args:
        raw_threshold: Threshold in the raw (atomless) statistic's space.
        saturating_fn: The monotone transform (e.g.
            :func:`sigmoid` for logit -> probability). ``None`` = identity
            (raw-space thresholds reported unchanged).

    Returns:
        Transformed threshold value.
    """
    if saturating_fn is None:
        return float(raw_threshold)
    return float(saturating_fn(raw_threshold))


def sigmoid(x: float) -> float:
    """Numerically stable logistic transform (threshold mapping helper)."""
    if x >= 0:
        return float(1.0 / (1.0 + math.exp(-x)))
    e = math.exp(x)
    return float(e / (1.0 + e))


def compare_rules(scores: Sequence[float], labels: Sequence[int],
                  target_fpr: float, delta: float = 0.05) -> dict:
    """All four threshold rules on one calibration split (evaluation workhorse).

    Args:
        scores: Calibration gate scores.
        labels: 0/1 labels (1 = present).
        target_fpr: Target false-accept rate.
        delta: LTT FWER level.

    Returns:
        Dict with ``strict``, ``rank``, ``conformal``, ``ltt`` rule outputs
        (each normalized to threshold/cal_fpr/cal_tpr/feasible/overshoot)
        plus ``diagnosis`` (tie mass, granularity, min_feasible_target) and
        ``n_neg``/``n_pos``.
    """
    s, l = _as_arrays(scores, labels)
    st = strict_threshold(scores, labels, target_fpr)
    rk = rank_threshold(scores, labels, target_fpr)
    cf = conformal_rank_threshold(scores, labels, target_fpr)
    lt = ltt_threshold(scores, labels, target_fpr, delta=delta)
    feas = strict_feasibility(scores, labels, target_fpr)

    def _norm(d: dict, thr_key: str = "threshold") -> dict:
        thr = d.get(thr_key)
        cal_fpr = d.get("fpr") if "fpr" in d else d.get("fpr_achieved", d.get("cal_fpr"))
        cal_tpr = d.get("tpr", d.get("cal_tpr"))
        ov = d.get("overshoot")
        if ov is None and cal_fpr is not None:
            ov = round(float(cal_fpr) - target_fpr, 6)
        return {
            "threshold": thr,
            "cal_fpr": None if cal_fpr is None else round(float(cal_fpr), 6),
            "cal_tpr": None if cal_tpr is None else round(float(cal_tpr), 4),
            "feasible": bool(d.get("feasible", thr is not None)),
            "overshoot": ov,
        }

    return {
        "strict": _norm(st),
        "rank": _norm(rk),
        "conformal": _norm(cf),
        "ltt": _norm(lt),
        "conformal_detail": cf,
        "ltt_detail": lt,
        "diagnosis": {
            "tie_mass_frac": feas["tie_mass_frac"],
            "granularity": feas["granularity"],
            "min_feasible_target": feas["min_feasible_target"],
            "negatives_at_ceiling": feas["negatives_at_ceiling"],
        },
        "n_neg": int((l == 0).sum()),
        "n_pos": int((l == 1).sum()),
        "target_fpr": target_fpr,
    }


def mc_conformal_coverage(m_cal: int = 400, m_test: int = 2000,
                          target_fpr: float = 0.01, tie_frac: float = 0.0,
                          n_rep: int = 400, seed: int = 0,
                          rule: str = "conformal") -> dict:
    """Monte Carlo verification of the deployment FA bound under exchangeability.

    Draws ``m_cal`` calibration negatives + ``m_test`` test negatives from
    one exchangeable distribution (Bernoulli-tie construction: a ``tie_frac``
    fraction of mass is pinned at the ceiling to mimic score saturation; the
    remainder is continuous), applies ``rule``, and measures the realized
    false-accept rate on the test negatives (the positives never enter --
    FPR control is a statement about negatives).

    Args:
        m_cal: Calibration negatives per replicate.
        m_test: Test negatives per replicate.
        target_fpr: Target FPR alpha.
        tie_frac: Fraction of mass pinned at the ceiling (0 = atomless).
        n_rep: Number of replicates.
        seed: RNG seed.
        rule: "conformal" or "rank" (the incumbent fallback).

    Returns:
        Dict with ``fa_rate_mean``, ``fa_rate_p95``, ``target_fpr``,
        ``bound`` (k/(m+1) for conformal), ``tie_aware_bound``, ``n_rep``,
        ``m_cal``, ``tie_frac``, ``rule``, ``within_sampling_error_frac``
        (fraction of replicates whose observed test FA rate is within
        2 standard errors of the tie-aware bound under binomial sampling
        noise at ``m_test`` -- a sampling-noise diagnostic only: the
        conformal guarantee is on ``E[FA]``, so per-replicate rates
        legitimately fluctuate around the bound and a raw
        ``P(observed <= bound)`` fraction is not a validity measure).
    """
    rng = np.random.default_rng(seed)
    fas = []
    n_pos = max(m_cal // 2, 1)  # positives: required by the rules' cal_tpr;
    # they never enter the FA measurement (test stream is negatives only).
    for _ in range(n_rep):
        all_s = rng.random(m_cal + m_test)
        # Pin the tie fraction at the ceiling (both cal and test -- same
        # exchangeable distribution).
        n_tie = int(round(tie_frac * (m_cal + m_test)))
        if n_tie:
            pin_idx = rng.choice(m_cal + m_test, size=n_tie, replace=False)
            all_s[pin_idx] = 1.0
        cal_neg, test = all_s[:m_cal], all_s[m_cal:]
        cal_pos = np.clip(rng.random(n_pos) + 0.3, 0.0, 1.0)
        cal = np.concatenate([cal_neg, cal_pos])
        cal_lab = np.concatenate([np.zeros(len(cal_neg), dtype=np.int64),
                                  np.ones(n_pos, dtype=np.int64)])
        if rule == "conformal":
            out = conformal_rank_threshold(cal, cal_lab, target_fpr)
        elif rule == "rank":
            out = rank_threshold(cal, cal_lab, target_fpr)
        else:
            raise ValueError(f"mc_conformal_coverage: unknown rule {rule}")
        thr = out["threshold"]
        if thr is None:
            fas.append(0.0)
            continue
        # Inert sentinel: nothing fires.
        fas.append(float((test >= thr).mean()))
    k = int(math.floor(target_fpr * (m_cal + 1)))
    tie_aware = (k + 1) / (m_cal + 1)
    # Sampling-noise diagnostic: observed per-replicate FA rates scatter
    # around E[FA] with binomial SE sqrt(p(1-p)/m_test); count replicates
    # within 2 SE of the tie-aware bound (not "at or below" it).
    se = math.sqrt(max(tie_aware * (1.0 - tie_aware), 0.0) / max(m_test, 1))
    return {
        "fa_rate_mean": round(float(np.mean(fas)), 6),
        "fa_rate_p95": round(float(np.percentile(fas, 95)), 6),
        "fa_rate_max": round(float(np.max(fas)), 6),
        "target_fpr": target_fpr,
        "bound": round(k / (m_cal + 1), 6),
        "tie_aware_bound": round(tie_aware, 6),
        "within_sampling_error_frac": round(
            float(np.mean(np.abs(np.asarray(fas) - tie_aware) <= 2.0 * se + 1e-12)), 4),
        "n_rep": n_rep, "m_cal": m_cal, "tie_frac": tie_frac, "rule": rule,
    }