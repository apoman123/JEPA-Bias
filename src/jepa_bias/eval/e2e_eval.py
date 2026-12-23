"""End-to-end biasing metrics: WER / B-WER / U-WER / anti-context / occurrence KER.

Implements the reporting standard from survey v3 §7 P1/P9 and proposal
§6.4: word-level error attribution (biased vs unbiased), anti-context false
insertion, and occurrence-level preservation (KeyASRBench-style).
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Word-level Levenshtein distance.

    Args:
        ref: Reference word sequence.
        hyp: Hypothesis word sequence.

    Returns:
        Edit distance.
    """
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def _alignment_ops(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, int, int]]:
    """Backtrace the DP alignment into edit operations.

    Args:
        ref: Reference words.
        hyp: Hypothesis words.

    Returns:
        List of (op, ref_idx, hyp_idx) with op in {"match", "sub", "del", "ins"}.
        For "ins", ref_idx is the index of the preceding ref token (-1 if none).
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            op = "match" if ref[i - 1] == hyp[j - 1] else "sub"
            ops.append((op, i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            # insertion of hyp[j-1]: attribute to the last consumed ref token
            prev_ref = i - 1 if i >= 1 else -1
            ops.append(("ins", prev_ref, j - 1))
            j -= 1
    ops.reverse()
    return ops


def wer(ref_words: Sequence[str], hyp_words: Sequence[str]) -> float:
    """Word error rate.

    Args:
        ref_words: Reference words.
        hyp_words: Hypothesis words.

    Returns:
        WER = edit_distance / max(len(ref), 1), clipped for reporting sanity.
    """
    if not ref_words and not hyp_words:
        return 0.0
    return edit_distance(ref_words, hyp_words) / max(len(ref_words), 1)


def split_errors(
    ref_words: Sequence[str],
    hyp_words: Sequence[str],
    bias_set: set[str],
) -> tuple[int, int, int, int]:
    """Attribute word errors to biased vs unbiased reference tokens.

    Substitutions/deletions attribute to the involved ref token; insertions
    attribute to the preceding ref token (or unbiased when none).

    Args:
        ref_words: Reference words.
        hyp_words: Hypothesis words.
        bias_set: Biased word set (case-sensitive exact match upstream).

    Returns:
        Tuple (b_errors, u_errors, b_tokens, u_tokens).
    """
    bias_cf = {w.casefold() for w in bias_set}
    b_err = u_err = 0
    for op, ri, _hi in _alignment_ops(ref_words, hyp_words):
        if op == "match":
            continue
        if op == "ins":
            if ri >= 0 and ref_words[ri].casefold() in bias_cf:
                b_err += 1
            else:
                u_err += 1
            continue
        # sub / del involve ref token ri
        if ri >= 0 and ref_words[ri].casefold() in bias_cf:
            b_err += 1
        else:
            u_err += 1
    ref_cf = [w.casefold() for w in ref_words]
    b_tokens = sum(1 for w in ref_cf if w in bias_cf)
    u_tokens = len(ref_cf) - b_tokens
    return b_err, u_err, b_tokens, u_tokens


def b_wer(ref_words: Sequence[str], hyp_words: Sequence[str], bias_set: set[str]) -> float:
    """Biased-token WER (errors on reference tokens in the bias set).

    Args:
        ref_words: Reference words.
        hyp_words: Hypothesis words.
        bias_set: Biased word set.

    Returns:
        B-WER = b_errors / max(b_tokens, 1).
    """
    b_err, _, b_tokens, _ = split_errors(ref_words, hyp_words, bias_set)
    return b_err / max(b_tokens, 1)


def u_wer(ref_words: Sequence[str], hyp_words: Sequence[str], bias_set: set[str]) -> float:
    """Unbiased-token WER (errors elsewhere; the over-biasing guard metric).

    Args:
        ref_words: Reference words.
        hyp_words: Hypothesis words.
        bias_set: Biased word set.

    Returns:
        U-WER = u_errors / max(u_tokens, 1).
    """
    _, u_err, _, u_tokens = split_errors(ref_words, hyp_words, bias_set)
    return u_err / max(u_tokens, 1)


def anti_context_score(
    refs: Sequence[Sequence[str]],
    hyps: Sequence[Sequence[str]],
    bias_set: set[str],
) -> float:
    """Anti-context false-insertion rate (Zhao 2019 style, simplified).

    Fraction of (ref, hyp) pairs whose hypothesis contains a bias word that
    the reference does not contain -- i.e., the gate let a word through that
    was not actually spoken.

    Args:
        refs: Reference word lists (anti-context utterances: bias words absent).
        hyps: Hypothesis word lists.
        bias_set: Biased word set.

    Returns:
        False-insertion rate in [0, 1]; 0.0 when no pairs are given.
    """
    if not refs:
        return 0.0
    bias_cf = {w.casefold() for w in bias_set}
    hits = 0
    for ref, hyp in zip(refs, hyps):
        ref_cf = Counter(w.casefold() for w in ref)
        for w in hyp:
            wc = w.casefold()
            if wc in bias_cf and ref_cf.get(wc, 0) == 0:
                hits += 1
                break
    return hits / len(refs)


def occurrence_ker(
    occurrences: Sequence[tuple[str, int, int]],
    hyp_words: Sequence[str],
) -> float:
    """Occurrence-level keyword error rate complement (KeyASRBench-style).

    An occurrence (word, start, end) is preserved when the hypothesis has
    enough copies of the word (count-aware, order-insensitive). KER is
    reported as 1 - lost/total per the KeyASRBench convention.

    Args:
        occurrences: List of (word, start, end) tuples annotated on the ref.
        hyp_words: Hypothesis words.

    Returns:
        1.0 when everything is preserved (or no occurrences exist);
        fraction lost otherwise.
    """
    if not occurrences:
        return 1.0
    available = Counter(w.casefold() for w in hyp_words)
    lost = 0
    for word, _s, _e in occurrences:
        wc = word.casefold()
        if available.get(wc, 0) > 0:
            available[wc] -= 1
        else:
            lost += 1
    return 1.0 - lost / len(occurrences)


def hotword_recall_f1(
    occurrences: Sequence[tuple[str, int, int]],
    ref_words: Sequence[str],
    hyp_words: Sequence[str],
    bias_set: set[str],
) -> tuple[float, float, float]:
    """Hotword recall / precision / F1 with count-aware false insertions.

    Args:
        occurrences: Occurrences (word, start, end) present in the reference.
        ref_words: Reference words.
        hyp_words: Hypothesis words.
        bias_set: Biased word set.

    Returns:
        Tuple (recall, precision, f1); all 0.0-safe.
    """
    if not occurrences:
        return 0.0, 0.0, 0.0
    available = Counter(w.casefold() for w in hyp_words)
    preserved = 0
    for word, _s, _e in occurrences:
        wc = word.casefold()
        if available.get(wc, 0) > 0:
            available[wc] -= 1
            preserved += 1
    recall = preserved / len(occurrences)

    ref_c = Counter(w.casefold() for w in ref_words)
    hyp_c = Counter(w.casefold() for w in hyp_words)
    bias_cf = {w.casefold() for w in bias_set}
    false_ins = 0
    for w, c in hyp_c.items():
        if w in bias_cf:
            false_ins += max(0, c - ref_c.get(w, 0))
    total_ins = preserved + false_ins
    precision = preserved / total_ins if total_ins else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return recall, precision, f1