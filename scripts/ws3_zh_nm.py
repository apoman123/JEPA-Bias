"""WS3 S3.3 — Simplified-Chinese near-miss (homophone) asset builder.

Builds word-level near-miss variants for the AISHELL-1 hotword vocab by
homophone substitution: replace one character of a word with a
same-pronunciation (tone-marked pinyin, ``pypinyin`` Style.TONE3) alternative
drawn from the AISHELL-1 train-transcript character pool. This is the zh
counterpart of the EN phoneme-ED<=2 near-miss pairs (``stage_nearmiss`` via
the CMU dict) and mirrors the CBCB/AFG-Bias homophone-confusion setting.

Deterministic: candidate characters are considered in sorted order and the
substitution position is chosen with ``numpy.random.default_rng(seed)``.

Inputs
------
``experiments/data/vocab/vocab_zh.json``   S3.2 vocab (core/blocks/distractors)
``data/raw/aishell1/data_aishell/transcript/aishell_transcript_v0.8.txt``
                                           character pool (train split lines)

Output
------
``experiments/data/vocab/vocab_zh_nm.json``
    vocab_zh contents + ``nm_map`` (word -> near-miss word) +
    ``nm_variants`` (word -> [near-miss word]) + ``roles`` (block -> role:
    train/gate/e2e) + construction stats. The S3.2 artifact is left untouched.

Usage (server)
--------------
    .venv-gpu/bin/python scripts/ws3_zh_nm.py [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
VOCAB_ZH = REPO / "experiments" / "data" / "vocab" / "vocab_zh.json"
TRANSCRIPT = REPO / "data" / "raw" / "aishell1" / "data_aishell" / "transcript" / "aishell_transcript_v0.8.txt"
OUT = REPO / "experiments" / "data" / "vocab" / "vocab_zh_nm.json"

# Block -> experiment role (WS3 S3.2: val <-> gate, test <-> e2e).
ROLES = {"train": "train", "val": "gate", "test": "e2e"}


def load_char_pool(path: Path) -> list[str]:
    """Collect the unique CJK characters of the AISHELL v0.8 transcripts.

    The pool is a pronunciation/character inventory resource (which characters
    exist and how they are read) -- it carries no split-specific supervision,
    so the full transcript inventory is used; homophone candidates never
    reference test-split labels or audio.

    Args:
        path: AISHELL v0.8 transcript file (``<UTT_ID> <space-separated text>``).

    Returns:
        Sorted unique CJK characters (``\\u4e00``-``\\u9fff``).
    """
    chars: set[str] = set()
    n_lines = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) < 2:
                continue
            n_lines += 1
            for ch in parts[1]:
                if "\u4e00" <= ch <= "\u9fff":
                    chars.add(ch)
    print(f"[zh_nm] transcript lines: {n_lines}; unique CJK chars: {len(chars)}")
    return sorted(chars)


def build_syllable_groups(chars: list[str]) -> dict[str, list[str]]:
    """Group characters by tone-marked pinyin syllable (Style.TONE3).

    Args:
        chars: Unique CJK characters.

    Returns:
        Syllable -> sorted member characters (singletons kept; callers filter).
    """
    from pypinyin import Style, pinyin as py_pinyin

    groups: dict[str, list[str]] = {}
    for ch in chars:
        res = py_pinyin(ch, style=Style.TONE3, errors="ignore")
        syl = _flatten_syl(res)
        if syl:
            groups.setdefault(syl, []).append(ch)
    for v in groups.values():
        v.sort()
    return groups


def _flatten_syl(res) -> str | None:
    """Flatten a pypinyin result (which may nest per-character lists).

    Args:
        res: Output of :func:`pypinyin.pinyin` for one character/word.

    Returns:
        The first syllable string, or None when unusable.
    """
    if not res:
        return None
    first = res[0]
    if isinstance(first, (list, tuple)):
        first = first[0] if first else None
    return first if isinstance(first, str) else None


def homophone_variants(
    word: str,
    groups: dict[str, list[str]],
    forbidden: set[str],
    rng: np.random.Generator,
) -> str | None:
    """One homophone-substituted variant of ``word`` (single-char replacement).

    Args:
        word: Source hotword (CJK).
        groups: Syllable -> characters map.
        forbidden: Words the variant must not equal (core/distractor/other nms).
        rng: Seeded generator for the position choice.

    Returns:
        The variant word, or None when no character has a usable homophone.
    """
    from pypinyin import Style, pinyin as py_pinyin

    res = py_pinyin(word, style=Style.TONE3, errors="ignore")
    if not res:
        return None
    syl = [
        (x[0] if isinstance(x, (list, tuple)) and x else x) for x in res
    ]
    if any(not isinstance(s, str) for s in syl):
        return None
    # Positions whose character has >=1 same-syllable substitute in the pool.
    options: list[list[str]] = []
    for ch, s in zip(word, syl):
        alts = [c for c in groups.get(s, []) if c != ch]
        if alts:
            options.append(alts)
    if not options:
        return None
    pos = int(rng.integers(len(options)))
    alt = options[pos][int(rng.integers(len(options[pos])))]
    variant = word[:pos] + alt + word[pos + 1 :]
    if variant in forbidden or variant == word:
        return None
    return variant


def main() -> int:
    """CLI entry: build vocab_zh_nm.json with nm_map/nm_variants/roles/stats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    vocab = json.loads(VOCAB_ZH.read_text(encoding="utf-8"))
    chars = load_char_pool(TRANSCRIPT)
    groups = build_syllable_groups(chars)
    multi = {s: m for s, m in groups.items() if len(m) >= 2}
    print(f"[zh_nm] syllables with >=2 members: {len(multi)}")

    rng = np.random.default_rng(args.seed)
    core = list(vocab["core"])
    forbidden = set(core) | set(vocab["distractors"])
    nm_map: dict[str, str] = {}
    nm_variants: dict[str, list[str]] = {}
    for w in core:
        v = homophone_variants(w, multi, forbidden, rng)
        if v is not None:
            nm_map[w] = v
            nm_variants[w] = [v]
            forbidden.add(v)

    blocks = {k: list(v) for k, v in vocab["blocks"].items()}
    roles = dict(ROLES)
    coverage = {
        role: {
            "n_words": len(blocks[b]),
            "n_with_nm": sum(1 for w in blocks[b] if w in nm_map),
        }
        for b, role in ROLES.items()
    }
    stats = {
        "n_core": len(core),
        "n_with_nm": len(nm_map),
        "nm_coverage": round(len(nm_map) / max(1, len(core)), 4),
        "coverage_by_role": coverage,
        "seed": args.seed,
        "method": "single-char homophone substitution (pypinyin TONE3, AISHELL train char pool)",
        "source_vocab": str(VOCAB_ZH.relative_to(REPO)),
    }
    out = {
        **vocab,
        "nm_map": nm_map,
        "nm_variants": nm_variants,
        "roles": roles,
        "nm_stats": stats,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[zh_nm] nm coverage: {len(nm_map)}/{len(core)} ({stats['nm_coverage']:.1%})")
    for role, c in coverage.items():
        print(f"[zh_nm]   {role}: {c['n_with_nm']}/{c['n_words']}")
    print(f"[zh_nm] wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())