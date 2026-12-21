"""CMU Pronouncing Dictionary G2P for English experiment words.

Downloads ``cmudict-0.7b`` once (cached under ``experiments/data/cmu/``),
parses word -> first-pronunciation ARPAbet sequence (stress digits stripped,
lowercased). Out-of-vocabulary words fall back to the repo's deterministic
stub G2P so the phoneme vocabulary stays closed and encoding never fails.

This replaces the ``stub_g2p`` placeholder for real-data runs (proposal
§12.1 step 4: near-miss generation must use real phoneme edit distance).
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

from prever_bias.models.text_tower import stub_g2p

CMU_URLS = [
    # verified 2026-12-21: SF mirror 200/3.7MB; cmu.edu + github mirrors as fallbacks
    "http://svn.code.sf.net/p/cmusphinx/code/trunk/cmudict/cmudict-0.7b",
    "https://www.speech.cs.cmu.edu/databases/cmudict/cmudict-0.7b",
    "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.txt",
]

_WORD_RE = re.compile(r"[a-z]+")


def ensure_cmudict(cache_dir: Path) -> Path:
    """Download cmudict-0.7b if not cached, trying mirrors in order.

    Args:
        cache_dir: Cache directory (created if missing).

    Returns:
        Path to the cached dictionary file.

    Raises:
        RuntimeError: When every mirror fails.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "cmudict-0.7b"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    errors = []
    for url in CMU_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PreVer-Bias-exp/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) < 1_000_000:
                raise ValueError(f"too small ({len(data)} bytes)")
            dest.write_bytes(data)
            return dest
        except Exception as exc:  # noqa: BLE001 - try next mirror
            errors.append(f"{url}: {exc}")
    raise RuntimeError(f"cmudict download failed: {errors}")


def load_cmudict(path: Path) -> dict[str, list[str]]:
    """Parse cmudict into word -> phoneme list (stress digits stripped).

    Multiple pronunciations: the first listed variant is used (the
    dictionary's default). Variant headers like ``WORD(2)`` are skipped.

    Args:
        path: Path to cmudict-0.7b.

    Returns:
        Lowercased word -> ARPAbet phoneme list (e.g. ``AH0`` -> ``ah``).
    """
    table: dict[str, list[str]] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if not line or line.startswith(";;;"):
            continue
        parts = line.split()
        if len(parts) < 2 or "(" in parts[0]:
            continue
        word = parts[0].lower()
        phonemes = [re.sub(r"\d+$", "", p).lower() for p in parts[1:]]
        if word not in table:
            table[word] = phonemes
    return table


def make_en_g2p(cmudict: dict[str, list[str]]):
    """Build an English G2P function with stub fallback for OOV words.

    Args:
        cmudict: Parsed CMU dict (word -> phonemes).

    Returns:
        Callable word -> list of phoneme symbols (CMU style; ``stub`` style
        for OOV words).
    """

    def g2p(word: str) -> list[str]:
        letters = _WORD_RE.findall(word.lower())
        key = "".join(letters)
        if key in cmudict:
            return cmudict[key]
        return stub_g2p(word)

    return g2p


def g2p_coverage(words: list[str], cmudict: dict[str, list[str]]) -> dict:
    """Report CMU-dict coverage for a word list.

    Args:
        words: Words to check.
        cmudict: Parsed CMU dict.

    Returns:
        Dict with n_words, n_in_dict, coverage (0-1).
    """
    hit = 0
    for w in words:
        key = "".join(_WORD_RE.findall(w.lower()))
        if key in cmudict:
            hit += 1
    return {
        "n_words": len(words),
        "n_in_dict": hit,
        "coverage": round(hit / max(1, len(words)), 4),
    }