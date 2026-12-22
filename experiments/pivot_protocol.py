"""Pivot E2E protocol fix: spoken-hotword references + LM/context scoring primitives.

PROTOCOL FIX (b_tokens=0 bug)
-----------------------------
The insertion-built ``e2e_pos`` items carry ``text`` = the BASE transcript
WITHOUT the inserted hotword, while the audio DOES contain it (overlay
insertion at ``pos_span_s``). Evaluating against the base text makes every
bias token count zero (``split_errors`` finds no reference token in the bias
set), so B-WER is unmeasurable (always 0) and hotword-F1 precision is
capped (every hypothesis copy of the hotword counts as a false insertion).

Fix (option (a) of the pivot plan, docs/PIVOT_E2E_PLAN.md): construct the
evaluation reference as ``base tokens + hotword token`` inserted at the text
position matching the audio insertion, mapped proportionally from
``pos_span_s[0] / background_duration`` (speech-rate-uniform approximation;
the insertion pipeline overlays the word audio at a fixed time, and the
test-pool transcripts have no word-level timestamps). The hotword token is
inserted as ONE token; distractor words are still drawn against the BASE
text (``build_bias_lists``), so the bias set intersects the corrected
reference in exactly the hotword (b_tokens == 1 per positive item).

The anti-context set keeps the base reference (no insertion) -- the
U-side false-accept + background-WER measurement is untouched.

LM/context disambiguation primitives
------------------------------------
``phonesim`` / ``first_pass_confirmation`` implement the linguistic-context
score for the hybrid gate: phoneme edit-distance similarity (CMU dict via
g2p, character fallback for OOV) between a candidate bias word and the
tokens of the utterance's unbiased first-pass hypothesis. Rationale: when
the calibrated acoustic gate is uncertain (borderline band), a phonetic
trace of the candidate in the utterance's own transcript corroborates
presence ("acoustic ambiguity, linguistic disambiguation").

All functions are pure/deterministic (no GPU, no IO beyond optional meta
loading) so they are unit-testable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize_words(text: str) -> list[str]:
    """Normalize a transcript to comparable word tokens (lowercase alnum).

    Args:
        text: Raw transcript text.

    Returns:
        List of word tokens (apostrophes kept inside tokens).
    """
    return _WORD_RE.findall(text.lower())


def load_seg_durations(data_dir: Path, split: str = "test") -> dict[str, float]:
    """Map segment id -> duration (seconds) for a built segment pool.

    Args:
        data_dir: experiments/data directory.
        split: Segment pool name (``test`` for the e2e background pool).

    Returns:
        Dict seg_id -> duration_s (empty when the pool is missing).
    """
    path = Path(data_dir) / "segments" / f"{split}.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        metas = json.load(f)
    return {str(m.get("id", "")): float(m.get("duration_s", 0.0)) for m in metas}


def build_spoken_reference(
    item: dict,
    seg_durations: dict[str, float] | None = None,
    audio_dur_s: float | None = None,
) -> list[str]:
    """Construct the corrected evaluation reference containing the hotword.

    Inserts the item's hotword token into the base transcript at the text
    position matching the audio insertion: ``round(pos_span_s[0] / duration
    * n_base_tokens)`` (uniform-speech-rate approximation of the overlay
    insertion point). Items without a hotword/span fall back to the base
    tokens unchanged (anti-context behaviour).

    Args:
        item: e2e item meta (``text`` / ``word`` / ``pos_span_s`` / ``seg_id``).
        seg_durations: Optional seg_id -> background duration map (preferred;
            the overlay insertion preserves background length).
        audio_dur_s: Fallback duration (inserted-audio length; equals the
            background duration except for end-padding cases).

    Returns:
        Reference word tokens (base tokens with the hotword inserted).
    """
    base = tokenize_words(item.get("text", ""))
    word = item.get("word")
    span = item.get("pos_span_s")
    if not word or not span:
        return base
    dur = 0.0
    if seg_durations and item.get("seg_id") in seg_durations:
        dur = seg_durations[item["seg_id"]]
    if dur <= 0:
        dur = float(audio_dur_s or 0.0)
    if dur <= 0:
        pos_frac = 0.0  # no duration info: append at the end (documented fallback)
    else:
        pos_frac = float(span[0]) / dur
    idx = int(round(pos_frac * len(base)))
    idx = max(0, min(idx, len(base)))
    ref = list(base)
    ref.insert(idx, str(word).lower())
    return ref


def b_tokens_verification(
    refs: list[list[str]],
    bias_lists: list[list[str]],
) -> dict:
    """Verify the fixed protocol: every positive reference contains a bias token.

    Args:
        refs: Corrected reference token lists (positive set).
        bias_lists: Per-item bias word lists.

    Returns:
        Dict with n_items, n_zero_b_tokens, mean_b_tokens, min_b_tokens,
        mean_bias_ref_overlap (how many bias words occur in the reference).
    """
    counts, overlaps = [], []
    for ref, bl in zip(refs, bias_lists):
        ref_cf = [w.casefold() for w in ref]
        bias_cf = {w.casefold() for w in bl}
        counts.append(sum(1 for w in ref_cf if w in bias_cf))
        overlaps.append(len(bias_cf & set(ref_cf)))
    counts_arr = np.asarray(counts, dtype=int)
    return {
        "n_items": len(refs),
        "n_zero_b_tokens": int((counts_arr == 0).sum()),
        "mean_b_tokens": float(counts_arr.mean()) if len(counts_arr) else 0.0,
        "min_b_tokens": int(counts_arr.min()) if len(counts_arr) else 0,
        "max_b_tokens": int(counts_arr.max()) if len(counts_arr) else 0,
        "mean_bias_ref_overlap": float(np.mean(overlaps)) if overlaps else 0.0,
        "pass": bool(len(counts_arr) and (counts_arr == 0).sum() == 0),
    }


def _phonemes(word: str, g2p_fn) -> list[str]:
    """Phoneme sequence for one word via g2p (stub fallback for OOV).

    Args:
        word: Raw word.
        g2p_fn: Grapheme-to-phoneme function (CMU-based).

    Returns:
        List of phoneme symbols (possibly stub characters for OOV).
    """
    return list(g2p_fn(word))


def _edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two short sequences.

    Args:
        a: First sequence.
        b: Second sequence.

    Returns:
        Edit distance.
    """
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def phonesim(w1: str, w2: str, g2p_fn) -> float:
    """Phonetic similarity in [0, 1] between two words (1 = identical).

    Uses CMU phoneme sequences via ``g2p_fn``; normalized phoneme edit
    distance ``1 - ed / max(len_ph)``. Equal words score 1.0; completely
    unrelated words score near 0.

    Args:
        w1: First word.
        w2: Second word.
        g2p_fn: Grapheme-to-phoneme function.

    Returns:
        Similarity in [0, 1] (0.0 when either word is empty).
    """
    if not w1 or not w2:
        return 0.0
    if w1.casefold() == w2.casefold():
        return 1.0
    p1 = _phonemes(w1, g2p_fn)
    p2 = _phonemes(w2, g2p_fn)
    if not p1 or not p2:
        return 0.0
    ed = _edit_distance(p1, p2)
    return float(max(0.0, 1.0 - ed / max(len(p1), len(p2))))


def first_pass_confirmation(
    hyp_tokens: list[str],
    word: str,
    g2p_fn,
    cache: dict | None = None,
) -> float:
    """Max phonetic similarity between a candidate word and first-pass tokens.

    The utterance's own unbiased transcript is the linguistic context: a
    phonetic trace of the candidate among the hypothesis tokens (e.g. a
    misrecognition of the spoken hotword) corroborates presence when the
    acoustic gate is borderline.

    Args:
        hyp_tokens: First-pass hypothesis word tokens.
        word: Candidate bias word.
        g2p_fn: Grapheme-to-phoneme function.
        cache: Optional (word, token) -> similarity memo dict.

    Returns:
        Max phonesim over hypothesis tokens (0.0 for empty hypothesis).
    """
    if not hyp_tokens:
        return 0.0
    best = 0.0
    wc = word.casefold()
    for t in hyp_tokens:
        tc = t.casefold()
        key = (wc, tc)
        if cache is not None and key in cache:
            s = cache[key]
        else:
            s = phonesim(wc, tc, g2p_fn)
            if cache is not None:
                cache[key] = s
        if s > best:
            best = s
    return float(best)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (equal-width binning).

    Args:
        probs: Predicted probabilities in [0, 1].
        labels: Binary ground-truth labels, same shape as ``probs``.
        n_bins: Number of equal-width bins.

    Returns:
        ECE = sum over bins of (count/n) * |bin accuracy - bin mean confidence|.
    """
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if not mask.any():
            continue
        acc = float(labels[mask].mean())
        conf = float(probs[mask].mean())
        ece += (float(mask.sum()) / len(probs)) * abs(acc - conf)
    return float(ece)


def auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney U, tie-corrected).

    Args:
        scores: Real-valued scores (higher = more positive).
        labels: Binary labels (1 = positive).

    Returns:
        AUC in [0, 1]; 0.5 when a class is missing.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0  # average rank of the tie group
        i = j + 1
    rank_sum_pos = float(ranks[labels == 1].sum())
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def threshold_at_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    target_fpr: float,
) -> tuple[float, float, float]:
    """Pick the smallest score threshold whose empirical FPR <= target.

    This maximizes TPR among feasible thresholds on the calibration split
    (same discipline as :class:`~prever_bias.models.calibrator.CalibratedGate`,
    but in raw-score space).

    Args:
        scores: Calibration scores.
        labels: Binary labels (1 = present).
        target_fpr: Maximum tolerated false-positive rate.

    Returns:
        Tuple (threshold, tpr, fpr) at the chosen operating point.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    neg = scores[labels == 0]
    if len(neg) == 0:
        return (float(np.max(scores)) if len(scores) else 0.0, 1.0, 0.0)
    for t in np.unique(scores):
        fpr = float((neg >= t).mean())
        if fpr <= target_fpr:
            tpr = float((scores[labels == 1] >= t).mean())
            return (float(t), tpr, fpr)
    t = float(np.max(scores)) + 1.0  # infeasible: accept nothing
    return (t, 0.0, 0.0)