"""Staged experiment-data builder (scaled-down proposal §12.1).

Builds, under ``experiments/data/``:

- ``vocab/vocab.json``          Rare5k-style hotword lists from LibriSpeech
                                train-clean-100 transcripts (core / distractors)
- ``nearmiss``                  phoneme-ED≤2 near-miss pairs via CMU dict
- ``segments/<split>.npz``      decoded LibriSpeech background pools
                                (train-clean-100 / dev-clean / test-clean)
- ``tts_cache/``                edge-tts renderings of the word pools
- ``inserted/<set>/``           insertion datasets: train / gate (3-class) /
                                e2e_pos / e2e_anti, waveforms + occurrence meta

Word-list discipline (proposal §12.1 step 2, train/val/test disjoint):
core hotwords are split into three disjoint blocks — train words, gate
words, e2e words — so the verifier never sees gate/e2e hotwords as training
positives. Distractor words (never spoken) are shared.

Usage:
    python experiments/build_experiment_data.py --stage all [--quick]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, SAMPLE_RATE, SEGMENT_SECONDS, log
from g2p_cmudict import ensure_cmudict, g2p_coverage, load_cmudict, make_en_g2p
from tts_backend import EdgeTTSBackend

from prever_bias.data.download import rare_words_from_transcripts
from prever_bias.data.insertion import InsertionPipeline

RAW_DIR = common.REPO_ROOT / "data" / "raw" / "librispeech_rare5k"
VOCAB_PATH = DATA_DIR / "vocab" / "vocab.json"

VOICES_TRAIN = [
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-ChristopherNeural",
]
VOICE_HOLDOUT = "en-US-AmberNeural"
ALL_VOICES = VOICES_TRAIN + [VOICE_HOLDOUT]

N_CORE = 500
N_DISTRACT = 1000
# Disjoint hotword blocks (§12.1 step 2): train / gate / e2e never overlap.
BLOCK = {"train": (0, 300), "gate": (300, 400), "e2e": (400, 500)}


# --------------------------------------------------------------------------
# parquet helpers
# --------------------------------------------------------------------------

def _read_column(parquet: Path, column: str) -> list:
    """Read one column from a parquet file (no audio decoding).

    Args:
        parquet: Parquet file path.
        column: Column name.

    Returns:
        List of values (len == n_rows).
    """
    import pyarrow.parquet as pq

    table = pq.read_table(str(parquet), columns=[column])
    return table[column].to_pylist()


def _decode_row_audio(row: dict) -> np.ndarray:
    """Decode one parquet row's audio struct to a float32 16 kHz waveform.

    Args:
        row: Row dict with an ``audio`` struct (bytes/path).

    Returns:
        1-D float32 waveform at 16 kHz.
    """
    import io

    import soundfile as sf

    from prever_bias.audio.resample import resample

    audio = row["audio"]
    raw = audio.get("bytes") if isinstance(audio, dict) else None
    if raw is None:
        raise ValueError("no audio bytes in row")
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    x = np.asarray(x, dtype=np.float32)
    if sr != SAMPLE_RATE:
        x = resample(x, sr, SAMPLE_RATE)
    return x


def _shard_paths(split: str) -> list[Path]:
    """Return parquet files for a LibriSpeech split.

    Args:
        split: One of ``train`` / ``dev`` / ``test`` (clean splits only).

    Returns:
        Sorted list of parquet paths.
    """
    mapping = {
        "train": RAW_DIR / "clean" / "train.100",
        "dev": RAW_DIR / "clean" / "validation",
        "test": RAW_DIR / "clean" / "test",
    }
    return sorted(mapping[split].glob("*.parquet"))


def _save_npz(path: Path, waveforms: list[np.ndarray], items: list[dict]) -> None:
    """Save variable-length waveforms + per-item meta as npz + json.

    Args:
        path: Base path (``.npz`` and ``.json`` siblings are written).
        waveforms: List of 1-D float32 arrays.
        items: Per-item metadata dicts.
    """
    offsets, cursor = [], 0
    flat_parts = []
    for w in waveforms:
        w = np.asarray(w, dtype=np.float32).reshape(-1)
        offsets.append(cursor)
        flat_parts.append(w)
        cursor += w.size
    flat = np.concatenate(flat_parts) if flat_parts else np.zeros(0, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path.with_suffix(".npz"),
        waveforms=flat,
        offsets=np.asarray(offsets, dtype=np.int64),
    )
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)


def _load_npz(path: Path) -> tuple[list[np.ndarray], list[dict]]:
    """Load a npz+json pair written by :func:`_save_npz`.

    Args:
        path: Base path (without suffix).

    Returns:
        Tuple (list of 1-D waveforms, list of meta dicts).
    """
    blob = np.load(path.with_suffix(".npz"))
    flat, offsets = blob["waveforms"], blob["offsets"]
    waveforms = [flat[o : o + (offsets[i + 1] - o if i + 1 < len(offsets) else flat.size)]
                 for i, o in enumerate(offsets)]
    with open(path.with_suffix(".json"), encoding="utf-8") as f:
        items = json.load(f)
    return waveforms, items


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def stage_vocab(quick: bool) -> dict:
    """Build Rare5k-style vocab from train-clean-100 transcripts.

    Args:
        quick: Scale counts down for pipeline debugging.

    Returns:
        The vocab dict (also written to disk).
    """
    n_core = 60 if quick else N_CORE
    n_distr = 120 if quick else N_DISTRACT
    texts: list[str] = []
    for shard in _shard_paths("train"):
        texts.extend(str(t) for t in _read_column(shard, "text"))
    log(f"vocab: {len(texts)} train-clean-100 transcripts")
    out = rare_words_from_transcripts(texts, n_common=5000, n_rare=5000)
    alpha = re.compile(r"^[a-z]+$")
    rare_filtered = [w for w in out["rare"] if alpha.match(w) and 3 <= len(w) <= 14]
    core = rare_filtered[:n_core]
    distractors = rare_filtered[n_core : n_core + n_distr]
    vocab = {
        "core": core,
        "distractors": distractors,
        "rare_pool": rare_filtered,
        "blocks": {k: list(range(v[0], v[1])) for k, v in BLOCK.items()},
        "stats": {
            "n_tokens": out["n_tokens"],
            "n_types": out["n_types"],
            "n_rare_filtered": len(rare_filtered),
            "n_core": len(core),
            "n_distractors": len(distractors),
            "source": "LibriSpeech train-clean-100 transcripts (Rare5k protocol, scaled)",
        },
    }
    common.write_json(VOCAB_PATH, vocab)
    log(f"vocab: core={len(core)} distractors={len(distractors)} -> {VOCAB_PATH}")
    return vocab


def stage_nearmiss(vocab: dict, quick: bool) -> dict:
    """Add phoneme-ED≤2 near-miss pairs (CMU retrieval) to the vocab file.

    Args:
        vocab: Existing vocab dict.
        quick: Reduce variants per word.

    Returns:
        Updated vocab dict.
    """
    from nearmiss import build_cmu_near_miss

    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    cov = g2p_coverage(vocab["core"] + vocab["distractors"], cmu)
    n_variants = 1 if quick else 2
    pool = vocab.get("rare_pool") or (vocab["core"] + vocab["distractors"])
    res = build_cmu_near_miss(
        vocab["core"], cmu, pool, min_ed=1, max_ed=2,
        n_variants=n_variants, seed=42,
    )
    pairs = res["pairs"]
    nm_map: dict[str, str] = {}
    nm_all: dict[str, list[str]] = {}
    for w, wp in pairs:
        nm_all.setdefault(w, []).append(wp)
        nm_map.setdefault(w, wp)
    vocab["nm_map"] = nm_map
    vocab["nm_variants"] = nm_all
    vocab["g2p"] = {
        "engine": "cmudict-0.7b",
        "coverage": cov,
        "nearmiss": {
            "method": "cmu-retrieval (phoneme ED in [1,2])",
            "ed_hist": res["ed_hist"],
            "n_oov": res["n_oov"],
            "n_unresolved": res["n_unresolved"],
            "pool_size": res["pool_size"],
        },
    }
    common.write_json(VOCAB_PATH, vocab)
    log(
        f"nearmiss: pairs={len(pairs)} ed_hist={res['ed_hist']} "
        f"oov={res['n_oov']} unresolved={res['n_unresolved']} "
        f"cmu_coverage={cov['coverage']} -> {VOCAB_PATH}"
    )
    del g2p  # kept for future phoneme-vocab reuse
    return vocab


def stage_segments(quick: bool) -> None:
    """Decode and cache background segment pools per split.

    Train/dev pools keep utterances >= 4.3 s (4 s crops); test keeps
    utterances <= 12 s for e2e runs.

    Args:
        quick: Scale pool sizes down.
    """
    n_train = 400 if quick else 3200
    n_dev = 200 if quick else 1500
    n_test = 200 if quick else 1200
    rng = np.random.default_rng(12345)

    for split, target, min_dur, max_dur in (
        ("train", n_train, 4.3, None),
        ("dev", n_dev, 4.3, None),
        ("test", n_test, 0.0, 12.0),
    ):
        out_path = DATA_DIR / "segments" / split
        if out_path.with_suffix(".npz").exists():
            log(f"segments[{split}]: exists, skip")
            continue
        # collect candidate rows across shards (deterministic shuffle below)
        cand: list[dict] = []
        for shard in _shard_paths(split):
            import pyarrow.parquet as pq

            table = pq.read_table(str(shard), columns=["id", "text", "audio"])
            for row in table.to_pylist():
                cand.append(row)
        rng.shuffle(cand)
        waveforms: list[np.ndarray] = []
        items: list[dict] = []
        for row in cand:
            if len(waveforms) >= target:
                break
            try:
                x = _decode_row_audio(row)
            except Exception:  # noqa: BLE001 - skip undecodable
                continue
            dur = x.size / SAMPLE_RATE
            if dur < min_dur or (max_dur is not None and dur > max_dur):
                continue
            waveforms.append(x)
            items.append({
                "id": str(row.get("id", "")),
                "text": str(row.get("text", "")),
                "duration_s": round(dur, 3),
            })
        _save_npz(out_path, waveforms, items)
        log(f"segments[{split}]: kept {len(waveforms)}/{len(cand)} utterances")


def stage_tts(vocab: dict, quick: bool) -> None:
    """Pre-render core + near-miss words with every voice (disk-cached).

    Args:
        vocab: Vocab dict (uses core + nm_variants).
        quick: Reduce concurrency only (same word set).
    """
    words = sorted(set(vocab["core"]) | {w for ws in vocab["nm_variants"].values() for w in ws})
    log(f"tts: {len(words)} words x {len(ALL_VOICES)} voices")
    for voice in ALL_VOICES:
        backend = EdgeTTSBackend(voice, DATA_DIR / "tts_cache")
        report = backend.synthesize_many(words, concurrency=4 if quick else 8)
        log(f"tts[{voice}]: {report}")
        if report["failed"]:
            # retry failures with prosody padding
            retry = EdgeTTSBackend(voice, DATA_DIR / "tts_cache")
            report2 = retry.synthesize_many(report["failed"], concurrency=4, pad=True)
            log(f"tts[{voice}] retry(pad): {report2}")


def _crop(background: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Take a seeded fixed-length crop (zero-pad when too short).

    Args:
        background: 1-D waveform.
        seconds: Crop length in seconds.
        rng: Seeded generator.

    Returns:
        Exactly ``seconds * SAMPLE_RATE`` samples.
    """
    need = int(seconds * SAMPLE_RATE)
    if background.size >= need:
        hi = background.size - need
        start = int(rng.integers(0, hi + 1)) if hi > 0 else 0
        return background[start : start + need]
    return np.pad(background, (0, need - background.size))


def _block_words(vocab: dict, block: str, quick: bool = False) -> list[str]:
    """Return the disjoint hotword block for a dataset role.

    Blocks are proportional fractions of the core list so ``--quick``
    (small core) keeps all three roles populated: train 0-60%, gate 60-80%,
    e2e 80-100% (full mode: 300/100/100 of 500).

    Args:
        vocab: Vocab dict.
        block: One of ``train`` / ``gate`` / ``e2e``.
        quick: Scale blocks proportionally to the actual core size.

    Returns:
        Word list for that block.
    """
    fracs = {"train": (0.0, 0.6), "gate": (0.6, 0.8), "e2e": (0.8, 1.0)}
    lo_f, hi_f = fracs[block]
    n = len(vocab["core"])
    lo = int(n * lo_f) if quick else BLOCK[block][0]
    hi = int(n * hi_f) if quick else BLOCK[block][1]
    return vocab["core"][lo:hi]


def stage_insert(vocab: dict, quick: bool) -> None:
    """Build the four insertion datasets (train / gate / e2e_pos / e2e_anti).

    Args:
        vocab: Vocab dict with nm_map.
        quick: Scale item counts down ~5x.
    """
    train_waveforms, train_items = _load_npz(DATA_DIR / "segments" / "train")
    dev_waveforms, dev_items = _load_npz(DATA_DIR / "segments" / "dev")
    test_waveforms, test_items = _load_npz(DATA_DIR / "segments" / "test")

    n_train = 400 if quick else 3000
    n_gate_class = 120 if quick else 600
    n_e2e_pos = 80 if quick else 400
    n_e2e_anti = 60 if quick else 300

    train_words = _block_words(vocab, "train", quick)
    gate_words = _block_words(vocab, "gate", quick)
    e2e_words = _block_words(vocab, "e2e", quick)
    nm_map = vocab["nm_map"]
    rng = np.random.default_rng(777)

    backends = {v: EdgeTTSBackend(v, DATA_DIR / "tts_cache") for v in ALL_VOICES}

    # ensure every word any set will insert is rendered (idempotent; covers
    # interrupted/partial tts stages)
    needed = sorted(
        set(train_words) | set(gate_words) | set(e2e_words)
        | {nm_map[w] for w in train_words + gate_words if w in nm_map}
    )
    for voice in ALL_VOICES:
        report = backends[voice].synthesize_many(needed, concurrency=8)
        if report["n_failed"]:
            retry = backends[voice].synthesize_many(report["failed"], concurrency=4, pad=True)
            log(f"tts[{voice}] insert-stage fill: new={report['n_new']} retry={retry['n_new']} failed={retry['n_failed']}")

    def make_pipeline(seed_offset: int) -> InsertionPipeline:
        return InsertionPipeline(
            sample_rate=SAMPLE_RATE,
            snr_db=(5.0, 25.0),
            speed_perturb_range=(0.9, 1.1),
            rir_prob=0.3,
            rng=np.random.default_rng(9000 + seed_offset),
        )

    # ---- train set: 4 s crops, 80% with pos+nm insertion (train voices) ----
    out = DATA_DIR / "inserted" / "train"
    if not out.with_suffix(".npz").exists():
        waves, items = [], []
        for i in range(n_train):
            seg_i = i % len(train_waveforms)
            crop = _crop(train_waveforms[seg_i], SEGMENT_SECONDS, rng)
            word = train_words[i % len(train_words)]
            insert = rng.uniform() < 0.8
            voice = VOICES_TRAIN[i % len(VOICES_TRAIN)]
            pipeline = make_pipeline(i)
            if insert:
                nm = nm_map.get(word)
                res = pipeline.insert_utterance(crop, word, nm, backends[voice])
                pos = next((o for o in res.occurrences if o.kind == "pos"), None)
                items.append({
                    "seg_id": train_items[seg_i]["id"], "text": train_items[seg_i]["text"],
                    "word": word, "nm_word": nm, "voice": voice, "inserted": True,
                    "pos_span_s": [pos.start_s, pos.end_s] if pos else None,
                    "nm_span_s": next((o.start_s for o in res.occurrences if o.kind == "near_miss"), None),
                    "cross_tts": False, "meta": res.meta,
                })
            else:
                items.append({
                    "seg_id": train_items[seg_i]["id"], "text": train_items[seg_i]["text"],
                    "word": word, "nm_word": None, "voice": voice, "inserted": False,
                    "pos_span_s": None, "nm_span_s": None, "cross_tts": False, "meta": {},
                })
            waves.append(res.audio if insert else crop)
        _save_npz(out, waves, items)
        log(f"insert[train]: {len(waves)} items")

    # ---- gate set: 3 classes x N (present / absent / near-miss decoy) ----
    out = DATA_DIR / "inserted" / "gate"
    if not out.with_suffix(".npz").exists():
        # Mode B needs a real near-miss decoy; skip words without one.
        gate_pool = [w for w in gate_words if w in nm_map and nm_map[w] != w]
        if not gate_pool:
            raise RuntimeError("no gate words with near-miss variants")
        waves, items = [], []
        class_offsets = {"present": 0, "absent": 1000, "nearmiss": 2000}
        for cls in ("present", "absent", "nearmiss"):
            for i in range(n_gate_class):
                seg_i = rng.integers(0, len(dev_waveforms))
                crop = _crop(dev_waveforms[seg_i], SEGMENT_SECONDS, rng)
                word = gate_pool[i % len(gate_pool)]
                nm = nm_map[word]
                cross = rng.uniform() < 0.2  # 20% cross-TTS hold-out slice
                voice = VOICE_HOLDOUT if cross else VOICES_TRAIN[i % len(VOICES_TRAIN)]
                pipeline = make_pipeline(class_offsets[cls] + i)
                if cls == "present":
                    res = pipeline.insert_utterance(crop, word, None, backends[voice])
                    pos = next(o for o in res.occurrences if o.kind == "pos")
                    span = [pos.start_s, pos.end_s]
                    audio = res.audio
                elif cls == "nearmiss":
                    res = pipeline.insert_utterance(crop, None, nm, backends[voice])
                    occ = next(o for o in res.occurrences if o.kind == "near_miss")
                    span = [occ.start_s, occ.end_s]
                    audio = res.audio
                else:
                    span_s = float(rng.uniform(0.3, SEGMENT_SECONDS - 0.8))
                    span = [span_s, span_s + 0.5]
                    audio = crop
                items.append({
                    "class": cls, "seg_id": dev_items[seg_i]["id"],
                    "text": dev_items[seg_i]["text"], "word": word, "nm_word": nm,
                    "voice": voice, "cross_tts": bool(cross), "span_s": span,
                })
                waves.append(audio)
        _save_npz(out, waves, items)
        log(f"insert[gate]: {len(waves)} items (3 classes)")

    # ---- e2e sets on full test-clean utterances ----
    core_set = set(vocab["core"])

    def _ref_contains_core(text: str) -> bool:
        toks = set(re.findall(r"[a-z']+", text.lower()))
        return bool(toks & {w.lower() for w in core_set})

    out = DATA_DIR / "inserted" / "e2e_pos"
    if not out.with_suffix(".npz").exists():
        waves, items = [], []
        pool = [i for i in range(len(test_waveforms)) if not _ref_contains_core(test_items[i]["text"])]
        for i in range(n_e2e_pos):
            seg_i = pool[(i * 7) % len(pool)]
            bg = test_waveforms[seg_i]
            word = e2e_words[i % len(e2e_words)]
            cross = rng.uniform() < 0.2
            voice = VOICE_HOLDOUT if cross else VOICES_TRAIN[i % len(VOICES_TRAIN)]
            pipeline = make_pipeline(2000 + i)
            res = pipeline.insert_utterance(bg, word, None, backends[voice])
            pos = next(o for o in res.occurrences if o.kind == "pos")
            items.append({
                "seg_id": test_items[seg_i]["id"], "text": test_items[seg_i]["text"],
                "word": word, "voice": voice, "cross_tts": bool(cross),
                "pos_span_s": [pos.start_s, pos.end_s],
            })
            waves.append(res.audio)
        _save_npz(out, waves, items)
        log(f"insert[e2e_pos]: {len(waves)} items")

    out = DATA_DIR / "inserted" / "e2e_anti"
    if not out.with_suffix(".npz").exists():
        waves, items = [], []
        pool = [i for i in range(len(test_waveforms)) if not _ref_contains_core(test_items[i]["text"])]
        for i in range(n_e2e_anti):
            seg_i = pool[(i * 11 + 3) % len(pool)]
            items.append({
                "seg_id": test_items[seg_i]["id"], "text": test_items[seg_i]["text"],
                "word": None, "voice": None, "cross_tts": False, "pos_span_s": None,
            })
            waves.append(test_waveforms[seg_i])
        _save_npz(out, waves, items)
        log(f"insert[e2e_anti]: {len(waves)} items")


def main() -> int:
    """CLI entry: run selected stages in dependency order.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["all", "vocab", "nearmiss", "segments", "tts", "insert"])
    parser.add_argument("--quick", action="store_true", help="scale counts down ~5x")
    args = parser.parse_args()

    common.ensure_dirs()
    stages = ["vocab", "nearmiss", "segments", "tts", "insert"] if args.stage == "all" else [args.stage]
    vocab = None
    if VOCAB_PATH.exists():
        vocab = common.read_json(VOCAB_PATH)
    for stage in stages:
        with common.Timer() as t:
            if stage == "vocab":
                vocab = stage_vocab(args.quick)
            elif stage == "nearmiss":
                vocab = stage_nearmiss(vocab or stage_vocab(args.quick), args.quick)
            elif stage == "segments":
                stage_segments(args.quick)
            elif stage == "tts":
                stage_tts(vocab or common.read_json(VOCAB_PATH), args.quick)
            elif stage == "insert":
                stage_insert(vocab or common.read_json(VOCAB_PATH), args.quick)
            log(f"stage {stage}: done in {t.elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())