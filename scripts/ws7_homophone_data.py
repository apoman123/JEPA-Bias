"""WS7 S1+S2 -- tiered homophone-distractor data builder (EN + zh), CPU-only.

Builds, per target hotword, a tiered distractor vocabulary (<= MAX_D/target)
for the WS7 homophone-stress experiment (docs/WS7_HOMOPHONE_STRESS_PLAN.md
§2.1/§2.2/§4 S1+S2). Pure data construction: no audio, no TTS, no GPU.

EN (S1, LibriSpeech rare5k pool)
--------------------------------
Targets: ``vocab.json`` core (500). Candidate pool: ``rare_pool`` minus core.
Tiers over CMU phoneme sequences (stress digits stripped, repo
``g2p_cmudict.load_cmudict`` convention):

- P0: phoneme-string IDENTICAL (ED 0, different word) -- true homophone.
- P1: phoneme Levenshtein == 1.
- P2: phoneme Levenshtein == 2.

Retrieval reuses ``experiments/nearmiss.py::build_cmu_near_miss`` (called
once per tier with ``min_ed == max_ed``). Targets missing from CMU are
reported as OOV with an empty set (the stub-G2P inverse map produces junk
words -- ``build_nearmiss_e2e.py`` explicitly excluded those -- so no stub
variants are fabricated here).

zh (S2, AISHELL-1 pool)
-----------------------
Targets: ``vocab_zh_nm.json`` core (1500). Candidate pool: unique CJK words
(len >= 2) of the AISHELL v0.8 transcripts (space-separated; pronunciation
inventory resource, same convention as ``scripts/ws3_zh_nm.py``) UNION the
``nm_map`` single-char homophone-substitution variants (repo asset, 1488).
Pinyin computed with ``pypinyin`` Style.TONE3 (phrase context, same call
convention as ws3_zh_nm); tiers:

- T1: TONE3 syllable sequence IDENTICAL -- true 同音词.
- T2: toneless sequence identical, TONE3 differs (tone-only difference).
- T3: toneless syllable-sequence Levenshtein == 1 (sub/ins/del), retrieved
  via a deletion-variant inverted index + exact ED verification
  (``prever_bias.data.hotwords.levenshtein``).

Tiers are mutually exclusive by construction (TONE3-equal implies
toneless-equal; T3 requires toneless ED == 1).

Substring filter (UGPCB, plan §2.2)
-----------------------------------
Both languages: a candidate is dropped when its text appears in the base
(background) transcript pool -- EN: word-token match (case-folded) over the
1200 test-clean e2e backgrounds (``segments/test.json``); zh: substring match
over whitespace-stripped texts of the 1200 AISHELL test-segment e2e
backgrounds (``segments/aishell_test.json`` ids joined to the transcript).
Prevents trivially-"correct" false accepts (leakage).

Fill order / determinism
------------------------
Per target: candidates sorted, then shuffled with ``random.Random(f"{seed}|{target}")``;
filled tier-priority (P0->P1->P2 / T1->T2->T3) up to 20. Fixed seed
(default 20261223). Coverage shortfalls (< 20) are reported honestly per
target and aggregated -- never padded with non-homophones.

1:1 balance prep (plan §2.2)
----------------------------
Each target record carries ``balance_seed`` (= seed + target index) and the
global ``balance_prep_protocol``: condition A (pos) = target spoken, the k
distractors only in the bias list; condition B (anti) = neither spoken, same
bias list; n_pos == n_anti (default 4/4, S3 may override, 1:1 invariant).
Same-TTS-voice rule for target+distractors is recorded in metadata; actual
TTS rendering is deferred to S3.

Outputs (default ``outputs/experiments/ws7_homophone/``)
--------------------------------------------------------
``en_homophone_distractors.json`` / ``zh_homophone_distractors.json``
(per-target tiered sets + meta + stats), flat ``*_distractors.csv``, and
``coverage_stats.json`` (both languages).

Usage (CPU-only, no GPU needed)
-------------------------------
    .venv/bin/python scripts/ws7_homophone_data.py [--seed 20261223]

Inputs (gitignored, copied from the server) under
``experiments/data/ws7_homophone/inputs/``: ``vocab/vocab.json``,
``vocab/vocab_zh_nm.json``, ``cmu/cmudict-0.7b``,
``aishell1/aishell_transcript_v0.8.txt``, ``segments/test.json``,
``segments/aishell_test.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "src"))

from g2p_cmudict import load_cmudict  # noqa: E402  (experiments asset, reused)
from nearmiss import build_cmu_near_miss  # noqa: E402  (experiments asset, reused)
from prever_bias.data.hotwords import levenshtein  # noqa: E402  (repo asset)

INPUTS = REPO / "experiments" / "data" / "ws7_homophone" / "inputs"
VOCAB_EN = INPUTS / "vocab" / "vocab.json"
VOCAB_ZH = INPUTS / "vocab" / "vocab_zh_nm.json"
CMUDICT = INPUTS / "cmu" / "cmudict-0.7b"
TRANSCRIPT_ZH = INPUTS / "aishell1" / "aishell_transcript_v0.8.txt"
SEG_TEST_EN = INPUTS / "segments" / "test.json"
SEG_TEST_ZH = INPUTS / "segments" / "aishell_test.json"

DEFAULT_SEED = 20261223
MAX_D = 20
RUN_SEEDS = [20261221, 20261222, 20261223]  # WS7 plan §2.2 run seeds

# Voice plan mirrors the existing EN/zh insertion pipelines
# (build_experiment_data.py / build_experiment_data_zh.py); actual TTS is S3.
TTS_VOICE_PLAN = {
    "rule": (
        "same TTS voice for target + any spoken distractor within an item "
        "(WS7 plan §2.2); rendering deferred to S3 -- this script is data-only"
    ),
    "en_voices": [
        "piper:en_US-lessac-high",
        "piper:en_US-ryan-medium",
        "piper:en_US-amy-medium",
        "piper:en_US-danny-low",
    ],
    "en_holdout_voice": "piper:en_US-joe-medium",
    "zh_voices": [
        "piper:zh_CN-huayan-medium",
        "zh-CN-XiaoxiaoNeural",
        "zh-CN-YunxiNeural",
        "zh-CN-YunyangNeural",
    ],
    "zh_holdout_voice": "zh-CN-YunjianNeural",
    "caveat": (
        "TTS-domain shift: LLM-Synth4KWS (confidence drops at FAR<1%), "
        "BR-ASR (synth/real mismatch) -- report mixed real+TTS check or note "
        "caveat in the paper"
    ),
}

BALANCE_PROTOCOL = {
    "condition_a_pos": (
        "target spoken in audio; the k homophone distractors are in the bias "
        "list but NOT spoken"
    ),
    "condition_b_anti": (
        "neither target nor distractors spoken; same bias list "
        "(target + k distractors) -> per-item false-accept probe"
    ),
    "invariant": "n_pos == n_anti per target (1:1 balance, plan §2.2)",
    "n_items_default": {"pos": 4, "anti": 4},
    "seed_rule": (
        "per-target balance_seed = DATA_SEED + target_index; run seeds "
        f"{RUN_SEEDS} per WS7 plan §2.2; S3 owns final item counts"
    ),
}

EN_TIER_DEFINITIONS = {
    "P0": "CMU phoneme sequence identical (ED 0, different word) -- true homophone",
    "P1": "CMU phoneme Levenshtein == 1 (stress digits stripped)",
    "P2": "CMU phoneme Levenshtein == 2 (stress digits stripped)",
}
ZH_TIER_DEFINITIONS = {
    "T1": "TONE3 pinyin sequence identical -- true 同音词",
    "T2": "toneless pinyin sequence identical, TONE3 differs (tone-only)",
    "T3": "toneless syllable-sequence Levenshtein == 1 (sub/ins/del)",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ALPHA_RE = re.compile(r"[a-z]+")
_TONE_DIGIT_RE = re.compile(r"\d+$")


def _rng_for(seed: int, key: str) -> random.Random:
    """Deterministic per-target RNG (string seed, stable across runs)."""
    return random.Random(f"{seed}|{key}")


def _bucket(n: int) -> str:
    """Coverage-count bucket label for stats histograms."""
    if n == 0:
        return "0"
    if n <= 4:
        return "1-4"
    if n <= 9:
        return "5-9"
    if n <= 14:
        return "10-14"
    if n <= 19:
        return "15-19"
    return "20"


def _agg_target_stats(records: list[dict], tier_names: list[str]) -> dict:
    """Aggregate per-target records into honest coverage stats."""
    n = len(records)
    counts = [r["n_distractors"] for r in records]
    full = [r for r in records if r["n_distractors"] >= MAX_D]
    empty = [r for r in records if r["n_distractors"] == 0]
    hist: dict[str, int] = defaultdict(int)
    for c in counts:
        hist[_bucket(c)] += 1
    tier_tot = {t: sum(r["tier_counts"][t] for r in records) for t in tier_names}
    return {
        "n_targets": n,
        "n_targets_with_ge1": sum(1 for c in counts if c >= 1),
        "n_targets_full_20": len(full),
        "n_targets_below_20": sum(1 for c in counts if c < MAX_D),
        "n_targets_empty": len(empty),
        "empty_targets": [r["target"] for r in empty],
        "total_distractors": sum(counts),
        "mean_per_target": round(sum(counts) / max(1, n), 2),
        "median_per_target": sorted(counts)[n // 2] if n else 0,
        "coverage_histogram": dict(sorted(hist.items())),
        "tier_totals": tier_tot,
        "tier_share": {t: round(v / max(1, sum(tier_tot.values())), 4)
                       for t, v in tier_tot.items()},
        "total_dropped_substring": sum(r["n_dropped_substring"] for r in records),
    }


def _by_block(records: list[dict], block_key: str) -> dict:
    """Per-block coverage (train / gate / e2e)."""
    out = {}
    blocks = sorted({r.get(block_key) or "none" for r in records})
    for b in blocks:
        sub = [r for r in records if (r.get(block_key) or "none") == b]
        out[b] = {
            "n_targets": len(sub),
            "mean_per_target": round(
                sum(r["n_distractors"] for r in sub) / max(1, len(sub)), 2),
            "n_below_20": sum(1 for r in sub if r["n_distractors"] < MAX_D),
        }
    return out


# ---------------------------------------------------------------------------
# EN (S1)
# ---------------------------------------------------------------------------

def load_en_base_tokens() -> set[str]:
    """Word-token set of the EN e2e background pool (test-clean, 1200 utts)."""
    items = json.loads(SEG_TEST_EN.read_text(encoding="utf-8"))
    tokens: set[str] = set()
    for it in items:
        tokens.update(_ALPHA_RE.findall(str(it.get("text", "")).lower()))
    return tokens


def build_en(seed: int) -> tuple[dict, list[dict]]:
    """Build EN tiered homophone distractors; returns (meta, target records)."""
    vocab = json.loads(VOCAB_EN.read_text(encoding="utf-8"))
    cmu = load_cmudict(CMUDICT)
    core: list[str] = list(vocab["core"])
    core_set = set(core)

    def cmu_key(w: str) -> str:
        return "".join(_ALPHA_RE.findall(w.lower()))

    pool = [w for w in dict.fromkeys(vocab["rare_pool"]) if w not in core_set]
    in_cmu = [w for w in core if cmu_key(w) in cmu]
    oov = [w for w in core if cmu_key(w) not in cmu]

    # Tier retrieval: reuse build_cmu_near_miss per tier (min_ed == max_ed).
    per_target: dict[str, dict[int, list[str]]] = defaultdict(
        lambda: {0: [], 1: [], 2: []})
    for ed in (0, 1, 2):
        res = build_cmu_near_miss(
            in_cmu, cmu, pool, min_ed=ed, max_ed=ed,
            n_variants=len(pool), seed=seed,
        )
        for w, cand in res["pairs"]:
            per_target[w][ed].append(cand)

    base_tokens = load_en_base_tokens()
    block_of: dict[str, str] = {}
    for blk, idxs in vocab["blocks"].items():
        for i in idxs:
            block_of[core[i]] = blk

    tier_names = ["P0", "P1", "P2"]
    records: list[dict] = []
    oov_set = set(oov)
    for i, w in enumerate(core):
        rec: dict = {
            "target_index": i,
            "target": w,
            "block": block_of.get(w),
            "oov": w in oov_set,
            "n_distractors": 0,
            "tier_counts": {t: 0 for t in tier_names},
            "n_candidates_pre_filter": {t: 0 for t in tier_names},
            "n_dropped_substring": 0,
            "balance_seed": seed + i,
            "distractors": [],
        }
        if not rec["oov"]:
            rng = _rng_for(seed, w)
            for ed, tier in ((0, "P0"), (1, "P1"), (2, "P2")):
                cands = sorted(set(per_target[w][ed]))
                rec["n_candidates_pre_filter"][tier] = len(cands)
                kept = [c for c in cands if c.lower() not in base_tokens]
                rec["n_dropped_substring"] += len(cands) - len(kept)
                rng.shuffle(kept)
                for c in kept[: MAX_D - len(rec["distractors"])]:
                    rec["distractors"].append({
                        "word": c,
                        "tier": tier,
                        "ed": ed,
                        "phonemes": cmu[cmu_key(c)],
                    })
                    rec["tier_counts"][tier] += 1
            rec["n_distractors"] = len(rec["distractors"])
        records.append(rec)

    meta = {
        "stage": "WS7 S1 (EN homophone distractors)",
        "language": "en",
        "generated_by": "scripts/ws7_homophone_data.py",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "max_distractors": MAX_D,
        "pool_source": "LibriSpeech rare5k pool (vocab.json rare_pool minus core)",
        "pool_size": len(pool),
        "phoneme_engine": "cmudict-0.7b (stress digits stripped, first pronunciation)",
        "tier_definitions": EN_TIER_DEFINITIONS,
        "fill_order": "P0 -> P1 -> P2, seeded shuffle within tier",
        "retrieval": "experiments/nearmiss.py::build_cmu_near_miss (per-tier calls)",
        "oov_policy": (
            "targets absent from CMU get an empty set (reported, not padded): "
            "the stub-G2P inverse map yields junk words (build_nearmiss_e2e.py "
            "excluded them), so no stub variants are fabricated"
        ),
        "substring_filter": {
            "rule": "drop candidate when its word token (case-folded) appears in "
                    "the base transcript pool",
            "base_pool": "experiments/data/segments/test.json -- 1200 test-clean "
                         "e2e background utterances",
            "granularity": "word-token membership (EN targets are single tokens)",
        },
        "tts_voice_plan": TTS_VOICE_PLAN,
        "balance_prep_protocol": BALANCE_PROTOCOL,
        "run_seeds": RUN_SEEDS,
    }
    return meta, records


# ---------------------------------------------------------------------------
# zh (S2)
# ---------------------------------------------------------------------------

def load_zh_transcript() -> tuple[dict[str, str], set[str]]:
    """Parse AISHELL v0.8 transcripts -> (utt_id -> raw text, word inventory).

    Words are space-separated CJK tokens (len >= 2); the inventory is a
    pronunciation resource (all splits), same convention as ws3_zh_nm.py.
    """
    utt_text: dict[str, str] = {}
    words: set[str] = set()
    with open(TRANSCRIPT_ZH, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) < 2:
                continue
            utt_id, text = parts
            utt_text[utt_id] = text
            for w in text.split():
                if len(w) >= 2 and _CJK_RE.fullmatch(w):
                    words.add(w)
    return utt_text, words


def load_zh_base_texts(utt_text: dict[str, str]) -> tuple[list[str], int]:
    """Whitespace-stripped texts of the 1200 AISHELL test e2e backgrounds."""
    metas = json.loads(SEG_TEST_ZH.read_text(encoding="utf-8"))
    texts, missing = [], 0
    for m in metas:
        t = utt_text.get(str(m["id"]))
        if t is None:
            missing += 1
            continue
        texts.append(re.sub(r"\s+", "", t))
    if missing:
        print(f"[ws7_zh] WARNING: {missing} test segment texts not found",
              file=sys.stderr)
    return texts, len(metas)


def _pinyin_tone3(word: str) -> list[str] | None:
    """TONE3 syllable list of a word (ws3_zh_nm call convention); None on fail."""
    from pypinyin import Style, pinyin as py_pinyin

    res = py_pinyin(word, style=Style.TONE3, errors="ignore")
    if not res:
        return None
    syls: list[str] = []
    for x in res:
        s = x[0] if isinstance(x, (list, tuple)) and x else x
        if not isinstance(s, str) or not s:
            return None
        syls.append(s)
    return syls or None


def _del_variants(syls: list[str]) -> list[tuple[str, ...]]:
    """All one-position-deletion variants of a syllable sequence."""
    return [tuple(syls[:i] + syls[i + 1:]) for i in range(len(syls))]


def build_zh(seed: int) -> tuple[dict, list[dict], dict]:
    """Build zh tiered homophone distractors; returns (meta, records, extra)."""
    vocab = json.loads(VOCAB_ZH.read_text(encoding="utf-8"))
    core: list[str] = list(vocab["core"])
    core_set = set(core)
    nm_map: dict[str, str] = vocab.get("nm_map", {})
    nm_values = {v for v in nm_map.values()
                 if len(v) >= 2 and _CJK_RE.fullmatch(v)}
    roles: dict[str, str] = vocab.get("roles", {})
    block_of: dict[str, str] = {}
    for blk, words in vocab["blocks"].items():
        for w in words:
            block_of[w] = blk

    utt_text, transcript_words = load_zh_transcript()
    pool = (transcript_words | nm_values) - core_set
    pool = sorted(pool)  # deterministic iteration

    # Pinyin cache (TONE3 + toneless) for pool + targets.
    tone3: dict[str, list[str]] = {}
    toneless: dict[str, list[str]] = {}
    pinyin_fail = 0
    for w in pool + core:
        s = _pinyin_tone3(w)
        if s is None:
            pinyin_fail += 1
            continue
        tone3[w] = s
        toneless[w] = [_TONE_DIGIT_RE.sub("", x) for x in s]

    # Inverted indexes over pool words with usable pinyin.
    idx_t1: dict[tuple[str, ...], list[str]] = defaultdict(list)
    idx_t2: dict[tuple[str, ...], list[str]] = defaultdict(list)
    idx_del: dict[tuple[str, ...], list[str]] = defaultdict(list)
    idx_full: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for w in pool:
        if w not in tone3:
            continue
        key = tuple(toneless[w])
        idx_t1[tuple(tone3[w])].append(w)
        idx_t2[key].append(w)
        idx_full[key].append(w)
        for v in _del_variants(toneless[w]):
            idx_del[v].append(w)
    for idx in (idx_t1, idx_t2, idx_del, idx_full):
        for v in idx.values():
            v.sort()

    base_texts, n_base = load_zh_base_texts(utt_text)
    # Substring membership set (len 2..8 covers the pool; longer falls back
    # to a direct scan).
    max_len = max((len(w) for w in pool), default=2)
    substr_set: set[str] = set()
    for t in base_texts:
        for i in range(len(t)):
            for L in range(2, min(max_len, 8) + 1):
                if i + L <= len(t):
                    substr_set.add(t[i:i + L])

    def _in_base(word: str) -> bool:
        if len(word) <= 8:
            return word in substr_set
        return any(word in t for t in base_texts)

    tier_names = ["T1", "T2", "T3"]
    records: list[dict] = []
    nm_used = 0
    for i, w in enumerate(core):
        rec: dict = {
            "target_index": i,
            "target": w,
            "block": block_of.get(w),
            "role": roles.get(block_of.get(w, ""), None),
            "oov": w not in tone3,
            "pinyin_tone3": tone3.get(w),
            "pinyin_toneless": toneless.get(w),
            "n_distractors": 0,
            "tier_counts": {t: 0 for t in tier_names},
            "n_candidates_pre_filter": {t: 0 for t in tier_names},
            "n_dropped_substring": 0,
            "balance_seed": seed + i,
            "distractors": [],
        }
        if not rec["oov"]:
            rng = _rng_for(seed, w)
            t3_key = tuple(tone3[w])
            tless_key = tuple(toneless[w])
            seen: set[str] = set()

            def _tier_cands(tier: str) -> list[str]:
                if tier == "T1":
                    cands = idx_t1.get(t3_key, [])
                elif tier == "T2":
                    cands = [c for c in idx_t2.get(tless_key, [])
                             if tuple(tone3[c]) != t3_key]
                else:  # T3: deletion-index union (sub/ins) + full-word index
                    # (del), then exact ED == 1 verify
                    delvars = _del_variants(toneless[w])
                    keys = [tless_key] + delvars
                    pool_c: set[str] = set()
                    for k in keys:
                        pool_c.update(idx_del.get(k, []))
                    for dv in delvars:
                        pool_c.update(idx_full.get(dv, []))
                    cands = [c for c in sorted(pool_c)
                             if c != w
                             and levenshtein(toneless[w], toneless[c]) == 1]
                return [c for c in cands if c != w and c not in seen]

            for tier in tier_names:
                cands = _tier_cands(tier)
                rec["n_candidates_pre_filter"][tier] = len(cands)
                kept = [c for c in cands if not _in_base(c)]
                rec["n_dropped_substring"] += len(cands) - len(kept)
                rng.shuffle(kept)
                for c in kept[: MAX_D - len(rec["distractors"])]:
                    seen.add(c)
                    rec["distractors"].append({
                        "word": c,
                        "tier": tier,
                        "ed": 0 if tier in ("T1", "T2") else 1,
                        "pinyin_tone3": tone3[c],
                        "pinyin_toneless": toneless[c],
                        "source": "nm_map" if c in nm_values else "transcript",
                    })
                    rec["tier_counts"][tier] += 1
                    if c in nm_values:
                        nm_used += 1
            rec["n_distractors"] = len(rec["distractors"])
        records.append(rec)

    meta = {
        "stage": "WS7 S2 (zh homophone distractors)",
        "language": "zh",
        "generated_by": "scripts/ws7_homophone_data.py",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "max_distractors": MAX_D,
        "pool_source": (
            "AISHELL-1 v0.8 transcript word inventory (space-separated CJK "
            "words, len>=2, all splits -- pronunciation resource, ws3_zh_nm "
            "convention) UNION nm_map homophone variants"
        ),
        "pool_size": len(pool),
        "nm_map_reused": len(nm_map),
        "pinyin_engine": "pypinyin Style.TONE3 (phrase context, heteronym=False)",
        "tier_definitions": ZH_TIER_DEFINITIONS,
        "tier_exclusivity": (
            "TONE3-equal implies toneless-equal; T3 requires toneless ED==1 "
            "-- tiers are mutually exclusive by construction"
        ),
        "fill_order": "T1 -> T2 -> T3, seeded shuffle within tier",
        "t3_retrieval": (
            "deletion-variant inverted index (sub/ins candidates) + full-word "
            "index on deletion variants (del candidates) + exact Levenshtein==1 "
            "verify (prever_bias.data.hotwords.levenshtein)"
        ),
        "oov_policy": (
            "targets whose pypinyin result is unusable get an empty set "
            "(reported, not padded)"
        ),
        "substring_filter": {
            "rule": "drop candidate when its text is a substring of any base "
                    "transcript (whitespace-stripped)",
            "base_pool": "experiments/data/segments/aishell_test.json ids "
                         "joined to AISHELL v0.8 transcripts -- 1200 test "
                         "e2e background utterances",
            "granularity": "strict substring (zh has no word boundaries; "
                           "conservative UGPCB-style overlap filter)",
        },
        "tts_voice_plan": TTS_VOICE_PLAN,
        "balance_prep_protocol": BALANCE_PROTOCOL,
        "run_seeds": RUN_SEEDS,
    }
    stats_extra = {"nm_map_variants_used_as_distractors": nm_used,
                   "pinyin_failures": pinyin_fail,
                   "n_base_texts": n_base}
    return meta, records, stats_extra


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------

def write_en(out_dir: Path, seed: int) -> dict:
    meta, records = build_en(seed)
    stats = _agg_target_stats(records, ["P0", "P1", "P2"])
    stats["by_block"] = _by_block(records, "block")
    stats["n_oov_targets"] = sum(1 for r in records if r["oov"])
    meta["stats"] = stats
    (out_dir / "en_homophone_distractors.json").write_text(
        json.dumps({"meta": meta, "targets": records}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    with open(out_dir / "en_homophone_distractors.csv", "w", newline="",
              encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["target", "block", "target_index", "tier", "ed",
                     "distractor", "phonemes"])
        for r in records:
            for d in r["distractors"]:
                wr.writerow([r["target"], r["block"], r["target_index"],
                             d["tier"], d["ed"], d["word"], " ".join(d["phonemes"])])
    return stats


def write_zh(out_dir: Path, seed: int) -> dict:
    meta, records, stats_extra = build_zh(seed)
    stats = _agg_target_stats(records, ["T1", "T2", "T3"])
    stats["by_block"] = _by_block(records, "block")
    stats.update(stats_extra)
    meta["stats"] = stats
    (out_dir / "zh_homophone_distractors.json").write_text(
        json.dumps({"meta": meta, "targets": records}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    with open(out_dir / "zh_homophone_distractors.csv", "w", newline="",
              encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["target", "block", "role", "target_index", "tier", "ed",
                     "distractor", "pinyin_tone3", "pinyin_toneless", "source"])
        for r in records:
            for d in r["distractors"]:
                wr.writerow([r["target"], r["block"], r.get("role"),
                             r["target_index"], d["tier"], d["ed"], d["word"],
                             " ".join(d["pinyin_tone3"]),
                             " ".join(d["pinyin_toneless"]), d["source"]])
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", default=str(REPO / "outputs" / "experiments" / "ws7_homophone"))
    parser.add_argument("--langs", default="en,zh")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    langs = {s.strip() for s in args.langs.split(",") if s.strip()}
    all_stats: dict = {"seed": args.seed, "max_distractors": MAX_D}

    if "en" in langs:
        en_stats = write_en(out_dir, args.seed)
        all_stats["en"] = en_stats
        print(f"[ws7] EN: targets={en_stats['n_targets']} "
              f">=1 distractor: {en_stats['n_targets_with_ge1']} "
              f"full-20: {en_stats['n_targets_full_20']} "
              f"total={en_stats['total_distractors']} "
              f"tiers={en_stats['tier_totals']} oov={en_stats['n_oov_targets']}")
    if "zh" in langs:
        zh_stats = write_zh(out_dir, args.seed)
        all_stats["zh"] = zh_stats
        print(f"[ws7] zh: targets={zh_stats['n_targets']} "
              f">=1 distractor: {zh_stats['n_targets_with_ge1']} "
              f"full-20: {zh_stats['n_targets_full_20']} "
              f"total={zh_stats['total_distractors']} "
              f"tiers={zh_stats['tier_totals']}")

    (out_dir / "coverage_stats.json").write_text(
        json.dumps(all_stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[ws7] wrote {out_dir}/ (en/zh json+csv + coverage_stats.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())