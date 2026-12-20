"""CTC dynamic-vocabulary activation: span-targeted score boosting (§4.3 path b).

For CTC/AED bases (e.g., Parakeet), gate-verified words boost the logits of
their target token columns *inside the verified time spans only* -- the CTC
analogue of the sparse mask. Prefix-tolerant span placement is a corpus/
alignment responsibility (docs/architecture.md notes the extension point).
"""

from __future__ import annotations

from dataclasses import dataclass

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