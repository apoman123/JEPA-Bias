"""CTC dynamic-vocabulary integration: span boosting (§4.3) + DVPA activation (§2.3).

This module hosts TWO distinct mechanisms:

1. Span-targeted score boosting (proposal §4.3 path b) -- JEPA-Bias's OWN
   CTC integration path. For CTC/AED bases (e.g., Parakeet), gate-verified
   words boost the logits of their target token columns *inside the verified
   time spans only* -- the CTC analogue of the sparse mask. Prefix-tolerant
   span placement is a corpus/alignment responsibility (docs/architecture.md
   notes the extension point).

2. DVPA confidence-activated decoding (Lin, Huang, Ren, Yang, Xie,
   "Contextualized Automatic Speech Recognition with Dynamic Vocabulary
   Prediction and Activation", Proc. Interspeech 2025, pp. 3174-3178,
   doi:10.21437/Interspeech.2025-1785; arXiv:2505.23077) -- the SOTA
   baseline reimplementation for the ``dvpa_conf_gate`` comparison arm.
   The paper's inference-time activation rule (§2.3): a candidate phrase is
   activated only when the probability of the best CTC alignment path of
   its FULL subword sequence surpasses a length-scaled threshold
   (k_i * tau), "ensuring robust performance across varying contextual
   phrase lengths"; incorrect bias is otherwise suppressed (abstract).
   See the section header below for the frozen-backbone deviations (D1-D3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def ctc_greedy_decode(logits: torch.Tensor, blank_id: int) -> list[int]:
    """CTC greedy collapse: argmax per frame, merge repeats, drop blanks.

    Args:
        logits: (T, V) frame logits.
        blank_id: Blank token id.

    Returns:
        List of label ids (blanks and immediate repeats removed).
    """
    if logits.dim() != 2:
        raise ValueError(f"expected (T, V) logits, got {tuple(logits.shape)}")
    ids = logits.argmax(dim=-1).tolist()
    # CTC rule: collapse immediate repeats first, then drop blanks.
    out: list[int] = []
    prev = None
    for i in ids:
        if i != prev and i != blank_id:
            out.append(i)
        prev = i
    return out


@dataclass
class SpanBoost:
    """One span-targeted boost instruction.

    Attributes:
        start: First frame index (inclusive).
        end: Last frame index (exclusive).
        token_ids: Target token ids to boost (verified word's subwords).
        bonus: Additive logit bonus.
    """

    start: int
    end: int
    token_ids: list[int]
    bonus: float


def boost_spans(logits: torch.Tensor, boosts: list[SpanBoost]) -> torch.Tensor:
    """Add span-targeted bonuses to CTC logits (copy, input unchanged).

    Args:
        logits: (T, V) frame logits from the frozen CTC model.
        boosts: SpanBoost instructions; spans are clamped to the logits range.

    Returns:
        Boosted logits copy.
    """
    if logits.dim() != 2:
        raise ValueError(f"expected (T, V) logits, got {tuple(logits.shape)}")
    out = logits.clone()
    t, v = out.shape
    for b in boosts:
        s = max(0, min(b.start, t))
        e = max(s, min(b.end, t))
        if e <= s:
            continue
        ids = [i for i in b.token_ids if 0 <= i < v]
        if not ids:
            continue
        out[s:e, ids] += float(b.bonus)
    return out


def verified_span_boosts(
    spans: list[tuple[int, int]],
    word_to_tokens: dict[str, list[int]],
    verified_words: list[str],
    bonus: float,
) -> list[SpanBoost]:
    """Build SpanBoost instructions for gate-verified words in given spans.

    Args:
        spans: (start, end) frame spans aligned 1:1 with verified_words.
        word_to_tokens: Word -> subword token id list (frozen tokenizer).
        verified_words: Words that passed the verification gate.
        bonus: Additive logit bonus.

    Returns:
        List of SpanBoost (spans with no known tokens are skipped).
    """
    boosts: list[SpanBoost] = []
    for (s, e), w in zip(spans, verified_words):
        tokens = word_to_tokens.get(w)
        if not tokens:
            continue
        boosts.append(SpanBoost(start=s, end=e, token_ids=list(tokens), bonus=bonus))
    return boosts


# ---------------------------------------------------------------------------
# DVPA confidence-activated decoding (Lin et al., Proc. Interspeech 2025).
#
# Paper structure vs this section:
#   §2.1-§2.2 (TRAINED prediction side: Conformer context encoder over the
#     bias list, bias-aware MHA+Transformer module, extended V+n dynamic-
#     vocabulary output layer, bias loss L = 0.3*L_ctc + 0.05*L_bias, TA
#     tail-addition labeling) -- NOT reproducible on a frozen backbone: the
#     paper itself freezes the base ASR and optimizes only the bias module
#     (§3.1), which the unified harness's frozen-backbone clause (proposal
#     §6.6.5) rules out. Deviation D1: acoustic evidence instead comes from
#     an off-the-shelf CTC spotter's frame posteriors (the paper's base is
#     CTC, so §2.3's path-confidence computation applies unchanged).
#   §2.3 (confidence activation) -- implemented below:
#     * confidence = probability of the highest-probability CTC alignment
#       path of the phrase's FULL subword sequence (§2.3: "we search for a
#       path corresponding to the contextual phrase sequence and use the
#       highest probability along this path as the confidence score").
#       dvpa_path_confidences() computes it blank-aware in log space.
#     * threshold = k_i * tau, k_i = phrase length (§2.3: "The confidence
#       threshold is set as ki * threshold ... ensuring robust performance
#       across varying contextual phrase lengths"). CTC path scores live
#       in log space, where the rule is equivalently
#       logconf - log(k_i) > log(tau); dvpa_length_adjusted() forms the
#       statistic, dvpa_calibrate_log_tau() the threshold.
#     * activation only when the threshold is surpassed, incorrect bias
#       suppressed (§2.3 + abstract): dvpa_fire_mask() / dvpa_injected_lists().
#     * Deviation D2: §2.3's j in [k_i-2, k_i+2] peak-anchored span search
#       presupposes the TRAINED bias-token predictor that yields the anchor
#       <b_i> (the CTC peak of the bias token); a frozen backbone has no
#       bias head, so the span search is subsumed by the global best-path
#       Viterbi (max over ALL alignments >= max over any j-restricted span),
#       and CTC blanks absorb the insertion/deletion variation the j-search
#       targets. The length-scaled threshold -- the paper's length-robustness
#       device -- is preserved verbatim and calibrated on this statistic.
#     * Deviation D3: the paper tunes tau on dev and publishes no value;
#       the harness calibrates log(tau) at the target FPR on the shared
#       hybrid 21-candidate split (same split/negatives/FPR as the CAR word
#       gate and ctc_ws_gate -- condition alignment), preserving the paper's
#       k_i * tau decision-rule FORM.
#     * Deviation (actuation): the paper REPLACES the identified CTC subword
#       run with the phrase; a frozen autoregressive backbone cannot perform
#       CTC label replacement, so activation is expressed through the
#       harness-standard sparse-mask logits-fusion injection (same path and
#       magnitude as every other arm). The span-boost functions above remain
#       the CTC-base actuation analogue (§4.3 path b).
# ---------------------------------------------------------------------------

DVPA_CONF_FLOOR = -1e9
"""Score floor for unalignable phrases (mirrors the CTC-WS convention in
experiments/ws2_arms.py::ctc_alignment_scores)."""


def dvpa_path_confidences(logp: np.ndarray, char_ids: np.ndarray,
                          lens: np.ndarray, blank_id: int) -> np.ndarray:
    """Best-path CTC log-confidence per phrase (§2.3 confidence score).

    The paper's confidence for a contextual phrase is the probability of
    the highest-probability CTC alignment path of the phrase's subword
    sequence within the frame posteriors (§2.3, Fig. 2b). In log space
    that is the blank-aware Viterbi best-path log-likelihood, summed over
    path frames (blanks included). The recurrence mirrors the CTC-WS
    convention used by ``experiments/ws2_arms.py::ctc_alignment_scores``
    (frozen for the ``ctc_ws_gate`` arm); this src-side copy is the DVPA
    mechanism's library home so it is unit-testable without the experiments
    tree:

    ``B[t, l] = logP(blank|t) + max(B[t-1, l], E[t-1, l])``
    ``E[t, l] = logP(c_l|t) + max(B[t-1, l-1], E[t-1, l-1] if c_l != c_{l-1})``

    (adjacent identical chars would collapse under CTC, so the E->E step
    requires a character change). Score = running max over frames of the
    final state at ``l = len(word)`` (best-prefix alignment likelihood;
    trailing blanks absorbed by B).

    The §2.3 span restriction (j in [k_i-2, k_i+2] peaks anchored at the
    predicted bias token) is NOT applied -- see deviation D2 in the section
    header: the global best path upper-bounds every span-restricted
    confidence, and no bias-token anchor exists on a frozen backbone.

    Args:
        logp: (T, V) log-softmax frame posteriors.
        char_ids: (n, L) padded phrase char-id rows (0 = pad, masked by lens).
        lens: (n,) phrase lengths k_i (chars/subwords).
        blank_id: CTC blank token id.

    Returns:
        (n,) best-path log-confidence (float64; DVPA_CONF_FLOOR for
        unalignable phrases, e.g. fewer frames than chars).

    Raises:
        ValueError: On shape mismatch or non-positive phrase lengths.
    """
    logp = np.asarray(logp, dtype=np.float64)
    char_ids = np.asarray(char_ids, dtype=np.int64)
    lens = np.asarray(lens, dtype=np.int64)
    if logp.ndim != 2:
        raise ValueError(f"dvpa: expected (T, V) logp, got {logp.shape}")
    if char_ids.ndim != 2:
        raise ValueError(f"dvpa: expected (n, L) char_ids, got {char_ids.shape}")
    if lens.ndim != 1 or lens.shape[0] != char_ids.shape[0]:
        raise ValueError("dvpa: lens/char_ids item count mismatch")
    n = char_ids.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if lens.min() < 1 or lens.max() > char_ids.shape[1]:
        raise ValueError("dvpa: phrase lengths must be in [1, L]")

    neg = float(DVPA_CONF_FLOOR)
    log_blank = logp[:, blank_id]
    B = np.full((n, char_ids.shape[1] + 1), neg, dtype=np.float64)
    E = np.full((n, char_ids.shape[1] + 1), neg, dtype=np.float64)
    B[:, 0] = 0.0
    best = np.full((n, char_ids.shape[1] + 1), neg, dtype=np.float64)
    prev = np.concatenate([np.zeros((n, 1), dtype=np.int64),
                           char_ids[:, :-1]], axis=1)
    adjacent_ok = char_ids != prev
    col_idx = np.arange(char_ids.shape[1])
    for t in range(logp.shape[0]):
        lb = log_blank[t]
        B_new = lb + np.maximum(B, E)
        char_logp = logp[t, char_ids]
        char_logp = np.where(col_idx[None, :] < lens[:, None], char_logp, neg)
        from_e = np.where(adjacent_ok, E[:, :char_ids.shape[1]], neg)
        E_new = np.full((n, char_ids.shape[1] + 1), neg, dtype=np.float64)
        E_new[:, 1:] = char_logp + np.maximum(B[:, :char_ids.shape[1]], from_e)
        B, E = B_new, E_new
        best = np.maximum(best, np.maximum(B, E))
    scores = best[np.arange(n), lens]
    return np.maximum(scores, neg)


def dvpa_length_adjusted(logconf: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """§2.3 length-scaled decision statistic: s_i = logconf_i - log(k_i).

    The paper thresholds the path PROBABILITY at ``k_i * tau`` ("The
    confidence threshold is set as ki * threshold, where ki denotes the
    length of the contextual phrase bi, ensuring robust performance across
    varying contextual phrase lengths", §2.3). CTC path scores live in log
    space, where the rule is equivalent:

        P(path) > k_i * tau  <=>  logconf_i - log(k_i) > log(tau)

    so ``s_i`` is the per-phrase statistic compared against ``log(tau)``
    by :func:`dvpa_fire_mask`. NOTE: this is NOT the CTC-WS per-char mean
    ``logconf / k_i`` used by the ``ctc_ws_gate`` arm -- the paper's k_i
    scaling is an additive log-space penalty (a multiplicative 1/k_i factor
    on the probability), a different decision rule.

    Args:
        logconf: (n,) best-path log-confidence (dvpa_path_confidences).
        lengths: (n,) phrase lengths k_i >= 1.

    Returns:
        (n,) float64 decision statistics.

    Raises:
        ValueError: On shape mismatch or non-positive lengths.
    """
    logconf = np.asarray(logconf, dtype=np.float64)
    k = np.asarray(lengths, dtype=np.float64)
    if logconf.shape != k.shape:
        raise ValueError("dvpa: logconf/lengths shape mismatch")
    if k.size and k.min() < 1.0:
        raise ValueError("dvpa: phrase lengths must be >= 1")
    return logconf - np.log(np.where(k > 0.0, k, 1.0))


def dvpa_calibrate_log_tau(stat_neg: np.ndarray, target_fpr: float) -> float:
    """Calibrate log(tau) so the empirical fire rate on stat_neg hits target_fpr.

    Same raw-quantile deployment discipline as the CAR word gate and
    ``ctc_ws_gate`` thresholds (``experiments/run_ws2_sota.py``:
    ``np.quantile(neg, 1 - DEPLOY_FPR)``) -- condition alignment: same
    hybrid split, same negative pool, same target FPR; only the decision
    statistic differs (DVPA §2.3 length-adjusted path confidence). The
    paper instead tunes tau on dev and publishes no value (deviation D3).

    Floor handling: DVPA_CONF_FLOOR entries (unalignable phrases) never
    fire at any finite threshold; if the floor mass covers the
    (1 - target_fpr) quantile the threshold lands on the floor and the gate
    can fire at most the usable mass -- conservative, never over target.

    Args:
        stat_neg: (m,) decision statistics of the negative pool
            (dvpa_length_adjusted output; may contain DVPA_CONF_FLOOR).
        target_fpr: target false-accept rate in (0, 1).

    Returns:
        log(tau) as a float.

    Raises:
        ValueError: On an empty pool or target_fpr outside (0, 1).
    """
    s = np.asarray(stat_neg, dtype=np.float64)
    if s.size == 0:
        raise ValueError("dvpa: empty negative pool")
    if not 0.0 < target_fpr < 1.0:
        raise ValueError(f"dvpa: target_fpr must be in (0, 1), got {target_fpr}")
    return float(np.quantile(s, 1.0 - target_fpr))


def dvpa_fire_mask(stat: np.ndarray, log_tau: float) -> np.ndarray:
    """§2.3 activation decision: fire iff stat > log(tau) ("surpasses").

    Strict inequality per the paper's wording ("If the maximum confidence
    surpasses the confidence threshold, the identified sequence is replaced
    with the predicted phrase"); with continuous scores this differs from
    the ``>=`` convention only on exact ties.

    Args:
        stat: (n,) decision statistics (dvpa_length_adjusted output).
        log_tau: calibrated log(tau) (dvpa_calibrate_log_tau).

    Returns:
        (n,) bool fire mask.
    """
    return np.asarray(stat, dtype=np.float64) > float(log_tau)


def dvpa_injected_lists(bias_lists: list, stat_rows: list,
                        log_tau: float) -> list[list[str]]:
    """Per-item activated (fired) phrase lists for harness injection.

    The paper's activation actuates the WHOLE phrase ("the identified
    sequence is replaced with the predicted phrase", §2.3) and candidates
    are judged independently at their own length-scaled threshold, so a
    phrase either fires entirely or not at all (phrase-integrity semantics
    -- the paper's core critique of subword-independent biasing, §1). On
    the unified harness the actuation is the standard logits-fusion
    injection of fired phrases (frozen AR backbone cannot perform CTC
    label replacement; see the section header).

    Args:
        bias_lists: Per-item lists of candidate phrase strings.
        stat_rows: Per-item arrays aligned with bias_lists
            (dvpa_length_adjusted output).
        log_tau: Calibrated log(tau).

    Returns:
        Per-item lists of fired phrases (original order preserved).

    Raises:
        ValueError: On item-count or row-length mismatch.
    """
    if len(bias_lists) != len(stat_rows):
        raise ValueError("dvpa: bias-list / stat-row item count mismatch")
    out: list[list[str]] = []
    for bl, row in zip(bias_lists, stat_rows):
        row = np.asarray(row, dtype=np.float64)
        if row.shape[0] != len(bl):
            raise ValueError("dvpa: stat row / bias list length mismatch")
        mask = dvpa_fire_mask(row, log_tau)
        out.append([w for w, m in zip(bl, mask.tolist()) if m])
    return out