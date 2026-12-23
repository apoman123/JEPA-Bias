"""False-accept mining (proposal §12.1 step 6).

Runs a frozen base ASR (no biasing) over in-domain audio and collects
occurrences where the base hypothesis hallucinates a vocabulary word that
is absent from the reference -- hard negatives that synthetic insertion
cannot produce, directly targeting the P3 false-accept distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class HardNegative:
    """One mined false-accept occurrence.

    Attributes:
        audio_id: Identifier of the source utterance.
        word: Vocabulary word hallucinated by the base ASR.
        hypothesis: Full base-ASR hypothesis words.
        reference: Full reference words.
    """

    audio_id: str
    word: str
    hypothesis: list[str] = field(default_factory=list)
    reference: list[str] = field(default_factory=list)


def mine_false_accepts(
    asr_fn,
    audios: dict[str, np.ndarray],
    references: dict[str, list[str]],
    vocab: set[str],
) -> list[HardNegative]:
    """Mine false-accept occurrences from a frozen base ASR.

    ``asr_fn(audio)`` must return either a list of hypothesis words or a
    ``(words, confidences)`` tuple (confidences are stored but the mining
    rule is set-difference based: a vocab word in the hypothesis but not in
    the reference counts as a hallucination hit).

    Args:
        asr_fn: Callable audio -> hypothesis words (or (words, confs)).
        audios: audio_id -> waveform mapping.
        references: audio_id -> reference word list.
        vocab: Vocabulary to watch for (casefolded internally).

    Returns:
        List of HardNegative records, sorted by (audio_id, word).
    """
    vocab_cf = {w.casefold() for w in vocab}
    pool: list[HardNegative] = []
    for audio_id, audio in audios.items():
        out = asr_fn(audio)
        if isinstance(out, tuple):
            hyp = list(out[0])
        else:
            hyp = list(out)
        ref = references.get(audio_id, [])
        ref_cf = {w.casefold() for w in ref}
        for w in hyp:
            if w.casefold() in vocab_cf and w.casefold() not in ref_cf:
                pool.append(HardNegative(audio_id=audio_id, word=w, hypothesis=hyp, reference=ref))
    pool.sort(key=lambda h: (h.audio_id, h.word))
    return pool


def audit_sample(pool: list[HardNegative], n: int = 100, seed: int = 0) -> list[HardNegative]:
    """Deterministically sample records for human audit (Gate 1 criterion).

    Args:
        pool: Mined hard-negative pool.
        n: Sample size.
        seed: Sampling seed.

    Returns:
        Sampled records (fewer than n if the pool is smaller).
    """
    if not pool:
        return []
    rng = np.random.default_rng(seed)
    n = min(n, len(pool))
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[i] for i in sorted(idx)]


def pool_summary(pool: list[HardNegative]) -> dict[str, float]:
    """Summary statistics for a mined pool.

    Args:
        pool: Mined hard-negative pool.

    Returns:
        Dict with n_records, n_utterances, n_unique_words, top_words.
    """
    utterances = {h.audio_id for h in pool}
    words: dict[str, int] = {}
    for h in pool:
        words[h.word] = words.get(h.word, 0) + 1
    top = sorted(words.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    return {
        "n_records": float(len(pool)),
        "n_utterances": float(len(utterances)),
        "n_unique_words": float(len(words)),
        "top_words": ";".join(f"{w}:{c}" for w, c in top),
    }