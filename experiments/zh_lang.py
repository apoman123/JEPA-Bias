"""WS3 S3.3 — Simplified-Chinese language + evaluation primitives.

zh counterpart of the EN evaluation stack (``whisper_asr.tokenize_words`` +
``pivot_protocol`` + ``prever_bias.eval.e2e_eval``), keeping the SAME metric
definitions with CER replacing WER where the unit changes:

- ``tokenize_zh``      AISHELL transcripts are space-separated; strip spaces
  and punctuation, emit CJK characters individually + ASCII-alnum runs (the
  zh analog of ``tokenize_words``).
- ``zh_g2p``           tone-marked pinyin syllables (``pypinyin`` Style.TONE3)
  per character — the "phoneme" stream for the verifier text tower and the
  window-length estimator (Mandarin syllable ≈ EN phoneme-run; the repo's
  masking docstring already sanctions syllable-count windows).
- ``build_spoken_reference_zh``
  mirror of ``pivot_protocol.build_spoken_reference`` at character granularity:
  insert the hotword's characters at the position matching the audio
  insertion point (uniform-speech-rate approximation).
- ``zh_split_errors``  mirror of ``e2e_eval.split_errors`` with SPAN-based
  bias attribution: a zh hotword is a multi-character string, so bias
  membership is the set of corrected-reference character positions covered
  by the inserted hotword span(s) instead of token-set membership.
- ``zh_hotword_recall_f1`` / ``zh_occurrence_ker`` / ``zh_anti_false_accept``
  count-aware substring matching on character sequences (the zh analog of
  the Counter-based word matching).

All functions are pure and deterministic; unit tests in
``tests/unit/test_zh_eval.py``.
"""

from __future__ import annotations

import re
from collections import Counter

from prever_bias.eval.e2e_eval import _alignment_ops, edit_distance

# ---------------------------------------------------------------------------
# Window-duration calibration (WS3 S3.3)
# ---------------------------------------------------------------------------
# Mandarin syllables are far longer than EN CMU phonemes. Measured on the
# rendered zh TTS pool (piper zh_CN-huayan-medium, 1500 core words):
# median 265 ms/char, p10-p90 = 228-314 ms/char; insertion applies speed
# perturbation 0.9-1.1x, widening the effective range to ~207-349 ms.
# The disc-head sliding scorer therefore uses the syllable range below in
# place of the EN phoneme prior (60, 80) ms -- masking.estimate_window_frames
# documents exactly this Mandarin usage ("syllable count works with
# ms_per_phoneme set to the syllable range", §12.3).
ZH_MS_PER_SYLLABLE: tuple[float, float] = (230.0, 320.0)
# CAR sliding windows: EN convention is 7 mel frames (~70 ms) per g2p unit;
# at ~265 ms/syllable and a 10 ms hop the zh analog is 26 frames.
ZH_FRAMES_PER_SYLLABLE: int = 26

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ALNUM_RE = re.compile(r"[a-z0-9]+")
# Punctuation/whitespace to drop before tokenizing (CJK + ASCII common set).
# The CJK quotes are literal characters: they are NOT ASCII quotes, so they
# cannot terminate the r"..." string. The character class spans two literals;
# the closing "]" lives at the end of the second one.
_DROP_RE = re.compile(
    r"[\s，。？！、；：﷓”‘’（）《》〈〉【】〔〕—…·"
    r""",.!?;:\"'()\[\]<>/\\|~`@#$%^&*_+=-]"""
)


def tokenize_zh(text: str) -> list[str]:
    """Normalize a transcript to comparable zh tokens.

    Drops spaces and punctuation (AISHELL v0.8 transcripts are space-
    separated per the S3.2 prep note), then emits each CJK character as one
    token and each ASCII-alnum run as one lowercased token.

    Args:
        text: Raw transcript or hypothesis text.

    Returns:
        List of character/run tokens.
    """
    cleaned = _DROP_RE.sub("", text)
    tokens: list[str] = []
    run: list[str] = []
    for ch in cleaned:
        if _CJK_RE.match(ch):
            if run:
                tokens.append("".join(run))
                run = []
            tokens.append(ch)
        elif ch.isalnum():
            run.append(ch.lower())
        else:
            if run:
                tokens.append("".join(run))
                run = []
    if run:
        tokens.append("".join(run))
    return tokens


def zh_g2p(word: str) -> list[str]:
    """Grapheme-to-"phoneme" for Simplified Chinese.

    Each CJK character maps to its tone-marked pinyin syllable (Style.TONE3,
    e.g. ``中`` -> ``zhong1``); non-CJK characters pass through lowercased
    (deterministic total function for mixed strings).

    Args:
        word: Raw word/utterance string.

    Returns:
        List of phoneme symbols (one per character).
    """
    from pypinyin import Style, pinyin as py_pinyin

    out: list[str] = []
    for ch in word:
        if _CJK_RE.match(ch):
            res = py_pinyin(ch, style=Style.TONE3, errors="ignore")
            syl = None
            if res:
                first = res[0]
                if isinstance(first, (list, tuple)):
                    first = first[0] if first else None
                if isinstance(first, str):
                    syl = first
            out.append(syl if syl else ch)
        else:
            out.append(ch.lower())
    return out


def _count_subseq(hay: list[str], needle: list[str]) -> int:
    """Count non-overlapping occurrences of ``needle`` in ``hay``.

    Args:
        hay: Hypothesis/reference token list.
        needle: Hotword token list (characters).

    Returns:
        Number of greedy left-to-right non-overlapping matches.
    """
    if not needle or len(needle) > len(hay):
        return 0
    count = 0
    i = 0
    n, m = len(hay), len(needle)
    while i <= n - m:
        if hay[i : i + m] == needle:
            count += 1
            i += m
        else:
            i += 1
    return count


def build_spoken_reference_zh(
    item: dict,
    seg_durations: dict[str, float] | None = None,
    audio_dur_s: float | None = None,
) -> tuple[list[str], list[tuple[int, int]]]:
    """Construct the corrected zh evaluation reference + bias spans.

    Mirror of ``pivot_protocol.build_spoken_reference`` at character
    granularity: the hotword's characters are inserted at
    ``round(pos_frac * n_base_tokens)``. Items without a hotword/span fall
    back to the base tokens unchanged (anti-context behaviour).

    Args:
        item: e2e item meta (``text`` / ``word`` / ``pos_span_s`` / ``seg_id``).
        seg_durations: Optional seg_id -> background duration map.
        audio_dur_s: Fallback duration for the insertion-position estimate.

    Returns:
        Tuple (reference token list, bias spans as (start, end) index pairs
        into the reference; empty for anti items).
    """
    base = tokenize_zh(item.get("text", ""))
    word = item.get("word")
    span = item.get("pos_span_s")
    if not word or not span:
        return base, []
    dur = 0.0
    if seg_durations and item.get("seg_id") in seg_durations:
        dur = seg_durations[item.get("seg_id", "")]
    if dur <= 0:
        dur = float(audio_dur_s or 0.0)
    pos_frac = 0.0 if dur <= 0 else float(span[0]) / dur
    idx = max(0, min(int(round(pos_frac * len(base))), len(base)))
    word_tokens = list(str(word))
    ref = base[:idx] + word_tokens + base[idx:]
    return ref, [(idx, idx + len(word_tokens))]


def zh_split_errors(
    ref: list[str],
    hyp: list[str],
    bias_spans: list[tuple[int, int]],
) -> tuple[int, int, int, int]:
    """Attribute alignment errors to biased vs unbiased reference positions.

    zh analog of ``e2e_eval.split_errors``: instead of token-set membership,
    a reference position is biased when it falls inside one of the inserted
    hotword spans of the corrected reference. Substitutions/deletions
    attribute to the involved ref position; insertions attribute to the
    preceding ref token (same convention as EN).

    Args:
        ref: Corrected reference token list.
        hyp: Hypothesis token list.
        bias_spans: (start, end) index pairs into ``ref`` (end-exclusive).

    Returns:
        Tuple (b_errors, u_errors, b_tokens, u_tokens).
    """
    biased = [False] * len(ref)
    for s, e in bias_spans:
        for i in range(max(0, s), min(len(ref), e)):
            biased[i] = True
    b_err = u_err = 0
    for op, ri, _hi in _alignment_ops(ref, hyp):
        if op == "match":
            continue
        if op == "ins":
            if ri >= 0 and biased[ri]:
                b_err += 1
            else:
                u_err += 1
            continue
        if ri >= 0 and biased[ri]:
            b_err += 1
        else:
            u_err += 1
    b_tokens = sum(biased)
    return b_err, u_err, b_tokens, len(ref) - b_tokens


def zh_b_cer(ref: list[str], hyp: list[str], bias_spans: list[tuple[int, int]]) -> float:
    """Biased-span character error rate (zh analog of ``b_wer``).

    Args:
        ref: Corrected reference token list.
        hyp: Hypothesis token list.
        bias_spans: Hotword spans in ``ref``.

    Returns:
        B-CER = b_errors / max(b_tokens, 1).
    """
    b_err, _u, b_tokens, _ut = zh_split_errors(ref, hyp, bias_spans)
    return b_err / max(b_tokens, 1)


def zh_u_cer(ref: list[str], hyp: list[str], bias_spans: list[tuple[int, int]]) -> float:
    """Unbiased-position character error rate (zh analog of ``u_wer``).

    Args:
        ref: Corrected reference token list.
        hyp: Hypothesis token list.
        bias_spans: Hotword spans in ``ref``.

    Returns:
        U-CER = u_errors / max(u_tokens, 1).
    """
    _b, u_err, _bt, u_tokens = zh_split_errors(ref, hyp, bias_spans)
    return u_err / max(u_tokens, 1)


def zh_cer(ref: list[str], hyp: list[str]) -> float:
    """Character error rate (reuses the generic edit-distance machinery).

    Args:
        ref: Reference token list.
        hyp: Hypothesis token list.

    Returns:
        CER = edit_distance / max(len(ref), 1).
    """
    if not ref and not hyp:
        return 0.0
    return edit_distance(ref, hyp) / max(len(ref), 1)


def zh_hotword_recall_f1(
    occurrences: list[tuple[str, float, float]],
    ref: list[str],
    hyp: list[str],
    bias_words: list[str],
) -> tuple[float, float, float]:
    """Hotword recall / precision / F1 with count-aware substring matching.

    zh analog of ``e2e_eval.hotword_recall_f1``: an occurrence is preserved
    when the hotword's character sequence appears at least once in the
    hypothesis (greedy non-overlapping count-aware, mirroring the EN
    decrement semantics). False insertions count hypothesis occurrences of
    bias words exceeding the reference occurrences.

    Args:
        occurrences: List of (hotword, start_s, end_s) on the reference.
        ref: Corrected reference token list.
        hyp: Hypothesis token list.
        bias_words: Per-item bias word list (strings).

    Returns:
        Tuple (recall, precision, f1); all 0.0-safe.
    """
    if not occurrences:
        return 0.0, 0.0, 0.0
    preserved = 0
    for word, _s, _e in occurrences:
        if _count_subseq(hyp, list(word)) > 0:
            preserved += 1
    recall = preserved / len(occurrences)

    false_ins = 0
    for w in bias_words:
        needle = list(w)
        false_ins += max(0, _count_subseq(hyp, needle) - _count_subseq(ref, needle))
    total_ins = preserved + false_ins
    precision = preserved / total_ins if total_ins else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return recall, precision, f1


def zh_occurrence_ker(
    occurrences: list[tuple[str, float, float]],
    hyp: list[str],
) -> float:
    """Occurrence-level keyword error rate complement (substring-based).

    zh analog of ``e2e_eval.occurrence_ker``: 1.0 when every hotword's
    character sequence survives in the hypothesis.

    Args:
        occurrences: List of (hotword, start_s, end_s).
        hyp: Hypothesis token list.

    Returns:
        1.0 - lost/total.
    """
    if not occurrences:
        return 1.0
    lost = sum(1 for word, _s, _e in occurrences if _count_subseq(hyp, list(word)) == 0)
    return 1.0 - lost / len(occurrences)


def zh_anti_false_accept(
    refs: list[list[str]],
    hyps: list[list[str]],
    bias_lists: list[list[str]],
) -> float:
    """Per-item anti-context false-accept rate (Zhao 2019 style, substring).

    A bias word of the item's list occurring in the hypothesis more times
    than in the reference counts as a false accept for that item (the EN
    Counter-membership check generalized to character sequences).

    Args:
        refs: Anti reference token lists (base text, no insertion).
        hyps: Anti hypothesis token lists.
        bias_lists: Per-item bias word lists.

    Returns:
        False-accept rate in [0, 1]; 0.0 when no items.
    """
    if not refs:
        return 0.0
    hits = 0
    for ref, hyp, bl in zip(refs, hyps, bias_lists):
        # EN: any hyp token in the bias set that the ref lacks. zh generalizes
        # the token to the hotword's character sequence (substring presence).
        if any(
            _count_subseq(hyp, list(w)) > 0 and _count_subseq(ref, list(w)) == 0
            for w in bl
        ):
            hits += 1
    return hits / len(refs)


def bias_words_in_text(text: str, words: list[str]) -> list[str]:
    """Words whose character sequence occurs in the (space-stripped) text.

    Used by the zh bias-list builder to exclude naturally-present hotwords
    from the distractor draw (the zh analog of ``tokenize_words`` membership
    in ``run_e2e.build_bias_lists``).

    Args:
        text: Raw utterance text.
        words: Candidate hotword strings.

    Returns:
        Subset of ``words`` present in the text.
    """
    cleaned = _DROP_RE.sub("", text)
    return [w for w in words if w in cleaned]