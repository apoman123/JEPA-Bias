#!/usr/bin/env python3
"""WS3 S3.2 — Chinese (Mandarin) hotword list construction for bilingual biasing.

Aligned to the AFG-Bias AISHELL-1 hotword setting (500-2000 words) and to the
SeACo-AISHELL1-NE protocol that AFG-Bias/UGPCB actually evaluate on
(SeACo-Paraformer repo, ICASSP 2023: dev 1334 utt/600 hotwords/371 R1,
test 808 utt/400 hotwords/226 R1 — verified against the repos' files).

Construction (TRAIN-split transcripts only — mirrors the English side, where
Rare5k-style lists come from train-clean-100 transcripts; proposal §12.1):

1. Entity candidates (M1 upgrade over the repo's M0 n-gram protocol):
   jieba POS tagging of the AISHELL-1 TRAIN transcripts; keep proper-noun
   tags nr (person) / ns (place) / nt (organization) / nrt (other proper),
   length >= 2, frequency-ranked. This mirrors SeACo's "part-of-speech
   tagging to generate name entity list" construction. Graceful fallback:
   when jieba is unavailable, step 1 is skipped and the pool is n-gram-only.
2. N-gram candidate pool (repo M0 protocol, ``zh_hotword_candidates``):
   Simplified-Chinese character n-grams (2-4 chars, min_freq >= 3) ranked
   by frequency — the documented ``docs/datasets.md`` AISHELL hotword plan.
3. Final list (default 1500 words, inside the AFG-Bias 500-2000 band):
   entities first (frequency-ranked), then n-gram candidates fill up to the
   target. Deterministic; Simplified characters kept verbatim.
4. Disjoint blocks (train-on-test discipline, EN mirror): contiguous slices
   of the frequency-ranked list — train 60% / val 20% / test 20%, matching
   the English ``BLOCK = {train: 0-300, gate: 300-400, e2e: 400-500}``
   proportions (val <-> gate, test <-> e2e roles). Pairwise disjointness is
   asserted, not assumed.
5. Distractors (EN mirror, N=1000): seeded sample from the n-gram pool
   excluding every hotword — never spoken in the insertion protocol.
6. SeACo comparability assets: the official SeACo dev/test hotword + R1 +
   uttid + text lists are copied verbatim to ``data/vocabs/seaco_aishell1/``
   and their counts re-verified; overlap with our blocks is measured and
   reported honestly (SeACo NEs come from dev/test transcripts, ours from
   train — incidental overlap of common words is possible and expected).

Outputs:
- ``data/vocabs/aishell_hotwords_zh.json``  — authoritative list + blocks +
  stats + construction metadata.
- ``experiments/data/vocab/vocab_zh.json``  — English-``vocab.json``-schema
  mirror (core/distractors/rare_pool/blocks/stats) for harness reuse; written
  only when ``experiments/data/vocab/`` exists (server data layout).

Usage:
    python scripts/ws3_zh_hotwords.py [--n-hotwords 1500] [--no-seaco]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from prever_bias.data.download import zh_hotword_candidates  # noqa: E402

DATA_ROOT = REPO_ROOT / "data"
RAW_DIR = DATA_ROOT / "raw" / "aishell1"
EXTRACTED_DIR = RAW_DIR / "data_aishell"
VOCABS_DIR = DATA_ROOT / "vocabs"
OUT_PATH = VOCABS_DIR / "aishell_hotwords_zh.json"
SEACO_RAW = DATA_ROOT / "raw" / "seaco_paraformer" / "SeACo-Paraformer" / "data"
SEACO_OUT = VOCABS_DIR / "seaco_aishell1"
VOCAB_ZH_PATH = REPO_ROOT / "experiments" / "data" / "vocab" / "vocab_zh.json"

# SeACo-Paraformer paper/repo figures (verified 2026-12-22 against the repo
# files downloaded from github.com/R1ckShi/SeACo-Paraformer).
SEACO_EXPECTED = {
    "dev": {"uttid": 1334, "hotword.txt": 600, "r1-hotword.txt": 371},
    "test": {"uttid": 808, "hotword.txt": 400, "r1-hotword.txt": 226},
}

# jieba POS tags treated as named entities (SeACo-style NE extraction).
NE_TAGS = {"nr", "ns", "nt", "nrt"}

BLOCK_RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}  # EN mirror: 300/100/100 of 500
N_DISTRACTORS = 1000  # EN mirror: N_DISTRACT = 1000
SEED = 0


def log(msg: str) -> None:
    """Print a timestamped progress line.

    Args:
        msg: Message text.
    """
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# transcript sourcing (TRAIN split only)
# --------------------------------------------------------------------------

def load_train_transcripts() -> list[str]:
    """Load Simplified-Chinese reference texts of the AISHELL-1 TRAIN split.

    Reads the official transcript file and keeps only lines whose utterance id
    resolves under ``data_aishell/wav/train/`` (the archive's split encoding).

    Returns:
        List of transcript texts (train split only).

    Raises:
        FileNotFoundError: When the extracted tree is missing.
    """
    transcript_files = sorted(EXTRACTED_DIR.rglob("*transcript*.txt"))
    if not transcript_files:
        raise FileNotFoundError(
            f"no transcript under {EXTRACTED_DIR} — run scripts/ws3_aishell_download.sh first"
        )
    wav_root = EXTRACTED_DIR / "wav"
    train_dir = next(
        (d for d in wav_root.iterdir() if d.is_dir() and d.name.lower() == "train"), None
    )
    if train_dir is None:
        raise FileNotFoundError(f"no train/ dir under {wav_root}")
    train_ids = {p.stem for p in train_dir.rglob("*.wav")}
    texts: list[str] = []
    utt_re = re.compile(r"^[A-Z]+\d+S\d+W\d+$")
    with open(transcript_files[0], encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2 and utt_re.match(parts[0]) and parts[0] in train_ids:
                texts.append(parts[1].strip())
    if not texts:
        raise RuntimeError("train transcripts empty — check extraction integrity")
    log(f"train transcripts: {len(texts)} utterances")
    return texts


# --------------------------------------------------------------------------
# candidate generation
# --------------------------------------------------------------------------

def jieba_entity_candidates(texts: list[str], min_len: int = 2) -> tuple[list[str], dict[str, int]]:
    """Extract named-entity candidates from transcripts via jieba POS tagging.

    Keeps tokens tagged nr (person) / ns (place) / nt (organization) / nrt
    (other proper noun) with length >= ``min_len``, CJK-only, frequency-ranked
    (ties: longer first, then lexicographic — same tie-break as
    ``zh_hotword_candidates``).

    Args:
        texts: Transcript lines (Simplified Chinese).
        min_len: Minimum token length in characters.

    Returns:
        Tuple (ranked entity list, {entity: frequency}). Empty list when
        jieba is not installed (M0 fallback — documented, not silent).
    """
    try:
        import jieba.posseg as pseg
    except ImportError:
        log("jieba unavailable -> entity stage skipped (n-gram-only pool, M0 protocol)")
        return [], {}
    freq: Counter = Counter()
    for line in texts:
        # AISHELL-1 v0.8 transcripts are space-separated (mixed char/word
        # tokens); strip whitespace so jieba re-segments clean text and
        # entities spanning token boundaries are not missed.
        clean = re.sub(r"\s+", "", line)
        for tok, flag in pseg.cut(clean):
            tok = tok.strip()
            if flag in NE_TAGS and len(tok) >= min_len:
                if all("\u4e00" <= ch <= "\u9fff" for ch in tok):
                    freq[tok] += 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    words = [w for w, _ in ranked]
    log(f"jieba NE candidates: {len(words)} (min_len={min_len})")
    return words, dict(ranked)


def split_blocks(hotwords: list[str]) -> dict[str, list[str]]:
    """Cut the frequency-ranked hotword list into disjoint train/val/test blocks.

    Contiguous slices at ``BLOCK_RATIOS`` — the English builder uses the same
    contiguous-slice pattern (``BLOCK = {train: (0, 300), gate: (300, 400),
    e2e: (400, 500)}``). Roles: val <-> gate, test <-> e2e.

    Args:
        hotwords: Final ranked hotword list.

    Returns:
        Dict {"train": [...], "val": [...], "test": [...]} — pairwise disjoint.
    """
    n = len(hotwords)
    n_train = int(round(n * BLOCK_RATIOS["train"]))
    n_val = int(round(n * BLOCK_RATIOS["val"]))
    return {
        "train": hotwords[:n_train],
        "val": hotwords[n_train : n_train + n_val],
        "test": hotwords[n_train + n_val :],
    }


def verify_disjoint(blocks: dict[str, list[str]], distractors: list[str]) -> dict:
    """Assert pairwise disjointness of blocks and distractors-vs-hotwords.

    Args:
        blocks: {"train"/"val"/"test": [words]}.
        distractors: Distractor word list.

    Returns:
        Stats dict with pairwise overlap counts (all must be 0).

    Raises:
        AssertionError: On any overlap (fail loudly — train-on-test discipline).
    """
    names = ["train", "val", "test"]
    overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ov = len(set(blocks[a]) & set(blocks[b]))
            overlaps[f"{a}&{b}"] = ov
            assert ov == 0, f"block overlap {a}&{b}: {ov}"
    hot = set(blocks["train"]) | set(blocks["val"]) | set(blocks["test"])
    ov_d = len(hot & set(distractors))
    overlaps["hotwords&distractors"] = ov_d
    assert ov_d == 0, f"hotword/distractor overlap: {ov_d}"
    return overlaps


# --------------------------------------------------------------------------
# SeACo comparability assets
# --------------------------------------------------------------------------

def copy_seaco_assets() -> dict:
    """Copy the official SeACo-AISHELL1-NE lists verbatim + verify counts.

    Sources: ``data/raw/seaco_paraformer/SeACo-Paraformer/data/{dev,test}/``
    (github.com/R1ckShi/SeACo-Paraformer, downloaded 2026-12-22). Files are
    copied unmodified; counts are re-checked against the paper figures.

    Returns:
        Stats dict per subset (counts + expected + match flag).

    Raises:
        FileNotFoundError: When the SeACo raw download is missing.
    """
    if not SEACO_RAW.is_dir():
        raise FileNotFoundError(f"{SEACO_RAW} missing (download SeACo-Paraformer repo)")
    stats: dict = {}
    for subset, expected in SEACO_EXPECTED.items():
        src = SEACO_RAW / subset
        dst = SEACO_OUT / subset
        dst.mkdir(parents=True, exist_ok=True)
        counts = {}
        for fname, exp_n in expected.items():
            s = src / fname
            if not s.exists():
                raise FileNotFoundError(f"missing SeACo file {s}")
            shutil.copy2(s, dst / fname)
            n = sum(1 for line in open(s, encoding="utf-8") if line.strip())
            counts[fname] = {"n": n, "expected": exp_n, "match": n == exp_n}
        stats[subset] = counts
        ok = all(c["match"] for c in counts.values())
        log(f"seaco[{subset}]: {counts} -> {'OK' if ok else 'MISMATCH'}")
    return stats


def seaco_overlap(blocks: dict[str, list[str]]) -> dict:
    """Measure overlap between SeACo hotword lists and our blocks (honesty).

    SeACo NE lists are built from AISHELL-1 dev/test transcripts; ours from
    train. Incidental overlap of common words is possible — measure, report,
    never hide.

    Args:
        blocks: Our train/val/test hotword blocks.

    Returns:
        Dict {subset: {list_name: {"n": ..., "overlap_with_our_hotwords": ...,
        "examples": [...]}}}.
    """
    out: dict = {}
    our_hot = set(blocks["train"]) | set(blocks["val"]) | set(blocks["test"])
    for subset in ("dev", "test"):
        out[subset] = {}
        for fname in ("hotword.txt", "r1-hotword.txt"):
            p = SEACO_OUT / subset / fname
            if not p.exists():
                continue
            words = [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
            ov = sorted(our_hot & set(words))
            out[subset][fname] = {
                "n": len(words),
                "overlap_with_our_hotwords": len(ov),
                "examples": ov[:10],
            }
    return out


# --------------------------------------------------------------------------
# main build
# --------------------------------------------------------------------------

def assemble_hotwords(entities: list[str], ngrams: list[str], n: int) -> list[str]:
    """Merge entity + n-gram candidates into the final ranked hotword list.

    Entities first (SeACo-style NEs, frequency-ranked), then n-gram candidates
    fill up to ``n``; deduplicated, order-preserving.

    Args:
        entities: Ranked named-entity candidates (may be empty — M0 fallback).
        ngrams: Ranked n-gram candidate pool.
        n: Target list size.

    Returns:
        Final hotword list (length ``n`` when the pool is large enough, else
        the full deduplicated pool).

    Raises:
        ValueError: When the combined pool cannot fill ``n`` words.
    """
    out: list[str] = []
    seen: set[str] = set()
    for w in entities + ngrams:
        if w not in seen:
            seen.add(w)
            out.append(w)
        if len(out) >= n:
            break
    out = out[:n]
    if len(out) < n:
        raise ValueError(f"candidate pool exhausted: only {len(out)} < {n}")
    return out


def build(n_hotwords: int = 1500, with_seaco: bool = True) -> dict:
    """Build the Chinese hotword list + disjoint blocks + comparability assets.

    Args:
        n_hotwords: Final list size (must stay inside the AFG-Bias 500-2000
            band; asserted).
        with_seaco: Copy + verify SeACo comparability assets.

    Returns:
        The output document dict (also written to ``aishell_hotwords_zh.json``).

    Raises:
        ValueError: When ``n_hotwords`` is outside 500-2000.
    """
    if not 500 <= n_hotwords <= 2000:
        raise ValueError(f"n_hotwords={n_hotwords} outside AFG-Bias 500-2000 band")
    texts = load_train_transcripts()
    entities, ent_freq = jieba_entity_candidates(texts)
    ngrams = zh_hotword_candidates(texts, n=3000, min_freq=3)

    # entities first (SeACo-style NEs), then n-gram candidates fill up
    hotwords = assemble_hotwords(entities, ngrams, n_hotwords)

    blocks = split_blocks(hotwords)
    # distractors: seeded sample of the n-gram pool minus every hotword
    import random

    rng = random.Random(SEED)
    hot_set = set(hotwords)
    distract_pool = [w for w in ngrams if w not in hot_set]
    distractors = rng.sample(distract_pool, min(N_DISTRACTORS, len(distract_pool)))
    overlaps = verify_disjoint(blocks, distractors)

    doc: dict = {
        "language": "zh-Hans (Mandarin, Simplified verbatim)",
        "source_dataset": "AISHELL-1 (OpenSLR-33), TRAIN split transcripts only",
        "hotwords": hotwords,
        "blocks": blocks,
        "distractors": distractors,
        "entity_freq_top50": dict(list(ent_freq.items())[:50]),
        "stats": {
            "n_hotwords": len(hotwords),
            "n_entities": len(entities),
            "n_ngrams_pool": len(ngrams),
            "n_distractors": len(distractors),
            "block_sizes": {k: len(v) for k, v in blocks.items()},
            "block_ratios": BLOCK_RATIOS,
            "seed": SEED,
        },
        "construction": {
            "protocol": (
                "jieba POS named entities (nr/ns/nt/nrt, len>=2) from AISHELL-1 TRAIN "
                "transcripts, frequency-ranked; filled to target with the repo M0 "
                "n-gram pool (2-4 chars, min_freq>=3); contiguous 60/20/20 blocks "
                "(EN mirror: train/gate/e2e = 300/100/100 of 500 core)"
            ),
            "alignment": (
                "AFG-Bias AISHELL-1 hotword band 500-2000 words; SeACo-AISHELL1-NE "
                "protocol (dev 1334 utt/600 hw, test 808 utt/400 hw) copied verbatim "
                "for Tier-2 comparability runs"
            ),
            "isolation": (
                "train-on-test discipline: block words never overlap (asserted); "
                "distractors never overlap hotwords (asserted); hotwords derived "
                "from TRAIN transcripts only (EN rare5k mirror)"
            ),
        },
    }
    if with_seaco:
        try:
            doc["seaco_assets"] = copy_seaco_assets()
            doc["seaco_overlap_with_our_hotwords"] = seaco_overlap(blocks)
            log(f"seaco overlap: {json.dumps(doc['seaco_overlap_with_our_hotwords'], ensure_ascii=False)}")
        except FileNotFoundError as exc:
            log(f"seaco assets skipped: {exc}")
            doc["seaco_assets"] = {"error": str(exc)}

    # sanity: inside the AFG-Bias band
    assert 500 <= len(hotwords) <= 2000
    VOCABS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"hotwords -> {OUT_PATH} ({len(hotwords)} words, blocks {doc['stats']['block_sizes']})")

    # English-schema mirror for harness reuse (only when the data layout exists)
    if VOCAB_ZH_PATH.parent.is_dir():
        mirror = {
            "core": hotwords,
            "distractors": distractors,
            "rare_pool": ngrams,
            "blocks": blocks,
            "stats": {
                **doc["stats"],
                "source": "AISHELL-1 train transcripts (WS3 S3.2, AFG-Bias-aligned)",
            },
        }
        VOCAB_ZH_PATH.write_text(json.dumps(mirror, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"vocab_zh mirror -> {VOCAB_ZH_PATH}")
    else:
        log(f"vocab_zh mirror skipped ({VOCAB_ZH_PATH.parent} missing — run on server)")
    return doc


def main() -> int:
    """CLI entry point.

    Returns:
        Exit code 0.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-hotwords", type=int, default=1500)
    ap.add_argument("--no-seaco", action="store_true", help="skip SeACo asset copy")
    args = ap.parse_args()
    build(n_hotwords=args.n_hotwords, with_seaco=not args.no_seaco)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())