"""Hotword list construction: disjoint splits and near-miss generation (§12.1).

Near-miss variants drive the Mode B counterfactual signal and the
anti-context evaluation set (proposal §6.4): phoneme edit distance <= 2
substitutions for English, same-pinyin different characters for Mandarin
(pass pinyin syllables as the phoneme stream).
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from prever_bias.models.text_tower import char_tokens, stub_g2p


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Element-wise Levenshtein distance over arbitrary sequences.

    Args:
        a: First sequence (e.g., list of phoneme symbols).
        b: Second sequence.

    Returns:
        Edit distance (insertions/deletions/substitutions, cost 1 each).
    """
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def split_vocab(
    words: list[str],
    freq_rank: dict[str, int] | None = None,
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
    n_bands: int = 4,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Frequency-stratified disjoint train/val/test split (proposal §12.1 step 2).

    Words are bucketed into frequency quantile bands; within each band they
    are shuffled (seeded) and split by ``ratios``. Guarantees disjointness
    and proportional representation of frequency bands in every split.

    Args:
        words: Full vocabulary.
        freq_rank: Optional word -> rank mapping (0 = most frequent). Words
            missing from the mapping go into a single bottom band.
        ratios: (train, val, test) proportions.
        n_bands: Number of frequency bands (1 disables stratification).
        seed: Shuffle seed.

    Returns:
        Dict {"train": [...], "val": [...], "test": [...]} with disjoint lists.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios}")
    rng = np.random.default_rng(seed)
    words = list(words)

    bands: list[list[str]] = [[] for _ in range(max(1, n_bands))]
    if freq_rank is not None:
        ranked = sorted(
            ((w, freq_rank.get(w, 10**9)) for w in words), key=lambda kv: kv[1]
        )
        per_band = max(1, len(ranked) // max(1, n_bands))
        for i, (w, _) in enumerate(ranked):
            bands[min(i // per_band, len(bands) - 1)].append(w)
    else:
        bands = [words]

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    names = ["train", "val", "test"]
    for band in bands:
        band = list(band)
        rng.shuffle(band)
        n = len(band)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        splits["train"].extend(band[:n_train])
        splits["val"].extend(band[n_train : n_train + n_val])
        splits["test"].extend(band[n_train + n_val :])
    return splits


def assert_disjoint(splits: dict[str, list[str]]) -> None:
    """Raise ValueError if any two splits share a word.

    Args:
        splits: Dict of split name -> word list.
    """
    seen: dict[str, str] = {}
    for name, words in splits.items():
        for w in words:
            if w in seen:
                raise ValueError(f"vocab leak: '{w}' in both {seen[w]} and {name}")
            seen[w] = name


def stub_char_for_symbol(symbol: str) -> str:
    """Inverse of :func:`stub_g2p`: a character whose stub phoneme is ``symbol``.

    Only valid for symbols produced by :func:`stub_g2p` (format ``pNN``).

    Args:
        symbol: Stub phoneme symbol, e.g. ``"p07"``.

    Returns:
        A printable ASCII character mapping back to that symbol.
    """
    if not symbol.startswith("p") or not symbol[1:].isdigit():
        raise ValueError(f"not a stub symbol: {symbol}")
    return chr(64 + int(symbol[1:]) % 64)


def phoneme_substitution_variants(
    phonemes: list[str],
    inventory: list[str],
    max_edits: int = 2,
    limit: int = 8,
) -> list[list[str]]:
    """Enumerate single-substitution phoneme variants within edit distance.

    Deterministic enumeration order. Only single-position substitutions are
    generated (each has Levenshtein distance exactly 1, so they pass whenever
    ``max_edits >= 1``; the parameter guards future multi-substitution
    extensions). Double substitutions are deliberately not enumerated
    (quadratic blow-up); the ED <= 2 near-miss contract is satisfied by the
    ED = 1 variants.

    Args:
        phonemes: Original phoneme sequence.
        inventory: Symbol pool to substitute from.
        max_edits: Maximum allowed edit distance (default 2).
        limit: Maximum variants returned.

    Returns:
        List of variant phoneme sequences (distinct from the original).
    """
    variants: list[list[str]] = []
    seen: set[tuple[str, ...]] = {tuple(phonemes)}
    positions = range(len(phonemes))
    for i in positions:
        for sym in inventory:
            if sym == phonemes[i]:
                continue
            cand = list(phonemes)
            cand[i] = sym
            if levenshtein(cand, phonemes) <= max_edits and tuple(cand) not in seen:
                seen.add(tuple(cand))
                variants.append(cand)
                if len(variants) >= limit:
                    return variants
    return variants


def build_near_miss_pairs(
    words: list[str],
    n_variants: int = 1,
    max_edits: int = 2,
    g2p_fn=stub_g2p,
    seed: int = 0,
) -> list[tuple[str, str]]:
    """Build (word, near-miss word) pairs via stub-G2P phoneme substitution.

    Word reconstruction uses :func:`stub_char_for_symbol`, so this is only
    exact for the stub G2P. With a real G2P, supply your own pair builder
    (extension point documented in docs/architecture.md); for Mandarin,
    feed pinyin syllables and use a homophone map instead.

    Args:
        words: Source vocabulary.
        n_variants: Near-miss variants per word (first n kept).
        max_edits: Max phoneme edit distance for a variant.
        g2p_fn: Grapheme-to-phoneme function (default stub).
        seed: Shuffle seed for variant selection.

    Returns:
        List of (word, near_word) tuples; words without feasible variants
        are skipped.
    """
    rng = np.random.default_rng(seed)
    inventory_set: set[str] = set()
    phoneme_map: dict[str, list[str]] = {}
    for w in words:
        ph = g2p_fn(w)
        phoneme_map[w] = ph
        inventory_set.update(ph)
    inventory = sorted(inventory_set)

    pairs: list[tuple[str, str]] = []
    for w in words:
        variants = phoneme_substitution_variants(phoneme_map[w], inventory, max_edits)
        if not variants:
            continue
        rng.shuffle(variants)
        chosen = variants[:n_variants]
        for v in chosen:
            near_chars = []
            for i, sym in enumerate(v):
                orig = phoneme_map[w][i] if i < len(phoneme_map[w]) else None
                near_chars.append(
                    stub_char_for_symbol(sym) if sym != orig else w[i]
                )
            near_word = "".join(near_chars)
            if near_word != w:
                pairs.append((w, near_word))
    return pairs


def vocab_stats(words: list[str], g2p_fn=stub_g2p) -> dict[str, float]:
    """Summary statistics for a vocabulary (sanity checks in tests).

    Args:
        words: Word list.
        g2p_fn: Grapheme-to-phoneme function.

    Returns:
        Dict with n_words, avg_chars, avg_phonemes, unique_symbols.
    """
    chars = [len(char_tokens(w)) for w in words]
    phon = [len(g2p_fn(w)) for w in words]
    symbols = {s for w in words for s in g2p_fn(w)}
    return {
        "n_words": float(len(words)),
        "avg_chars": float(np.mean(chars)) if chars else 0.0,
        "avg_phonemes": float(np.mean(phon)) if phon else 0.0,
        "unique_symbols": float(len(symbols)),
    }


def distractor_sampling(
    pool: list[str],
    n: int,
    exclude: set[str] | None = None,
    seed: int = 0,
) -> list[str]:
    """Sample n distractor words from a pool (distractor-sweep protocol).

    Args:
        pool: Candidate distractor vocabulary.
        n: Number to sample.
        exclude: Words to never sample (e.g., the active hotword set).
        seed: Sampling seed.

    Returns:
        List of sampled distractors (fewer than n if the pool is small).
    """
    exclude = exclude or set()
    candidates = [w for w in pool if w not in exclude]
    if n <= 0 or not candidates:
        return []
    rng = np.random.default_rng(seed)
    n = min(n, len(candidates))
    idx = rng.choice(len(candidates), size=n, replace=False)
    return [candidates[i] for i in idx]


def bias_word_counts(hyp_words: list[str], ref_words: list[str], bias_set: set[str]) -> Counter:
    """Count bias-word over-generation in a hypothesis vs reference.

    Args:
        hyp_words: Hypothesis words.
        ref_words: Reference words.
        bias_set: Set of bias words (casefolded downstream).

    Returns:
        Counter of bias words with positive over-count (hyp minus ref).
    """
    hyp_c = Counter(w.casefold() for w in hyp_words)
    ref_c = Counter(w.casefold() for w in ref_words)
    bias_cf = {b.casefold() for b in bias_set}
    over: Counter = Counter()
    for w, c in hyp_c.items():
        if w in bias_cf and c > ref_c.get(w, 0):
            over[w] = c - ref_c.get(w, 0)
    return over