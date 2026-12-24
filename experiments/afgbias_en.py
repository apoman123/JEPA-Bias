"""English AFG-Bias scaled reproduction -- training-data builder.

Builds the expanded English training set for the faithful AFG-Bias EN
reproduction (frozen Whisper-large-v3 backbone; mechanism reused from
``afgbias_whisper.py``). Outputs land under ``experiments/data/inserted_en_scale/``
and ``experiments/data/vocab/train_vocab_en_scale.json`` so they never collide
with the shared ``inserted/`` sets used by the zh (sa-1) track.

What is built
-------------
1. ``train_vocab_en_scale.json`` -- the expanded EN train hotword vocabulary:
       (rare_pool - gate - e2e)  U  distractors  U  train_block  U  (nm_variants - gate - e2e)
   ~4.7k rare-domain words, ALL already TTS-rendered in ``piper_cache`` (free).
   HARD ASSERTION: disjoint from the eval target blocks (gate, e2e) -- the
   model never sees an eval hotword as a training positive (no vocab memorization).

2. ``inserted_en_scale/train.{npz,json}`` -- in-context insertion items: a TTS
   hotword (known span) inserted into a natural LibriSpeech background crop,
   covering the expanded vocab uniformly. Same insertion protocol (SNR 5-25 dB,
   speed 0.9-1.1, RIR 0.3, 4 s crops, 4 piper train voices) as the shared
   ``inserted/train`` set, so train/eval domains match.

Deviation (honest flag)
-----------------------
The paper samples dynamic char-spans from NATURAL transcripts. Natural
LibriSpeech transcripts carry no word-level timestamps, and forced-alignment
tooling is unavailable in this environment, so per-word acoustic spans cannot
be estimated reliably. We therefore use the harness's insertion protocol
(TTS hotword at a KNOWN span on natural background) -- which is exactly the
domain of our insertion-based eval harness -- scaled to the full rare-domain
vocab. The AFG module's CAR retrieval is span-free (sliding-window alignment
over full-utterance frames), so natural-transcript module training remains a
feasible future extension; this builder keeps the span-known insertion route
that the unit-tested mechanism already consumes.

Usage:
    python experiments/afgbias_en.py --stage vocab
    python experiments/afgbias_en.py --stage gen-insert --n-items 9400
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import DATA_DIR, SAMPLE_RATE, SEGMENT_SECONDS, log, write_json, read_json
from tts_backend import make_backend
from jepa_bias.data.insertion import InsertionPipeline

# Mirror build_experiment_data.py conventions (kept local to avoid heavy import).
VOICES_TRAIN = [
    "piper:en_US-lessac-high",
    "piper:en_US-ryan-medium",
    "piper:en_US-amy-medium",
    "piper:en_US-danny-low",
]
PIPER_MODELS = DATA_DIR / "piper_models"
PIPER_CACHE = DATA_DIR / "piper_cache"
VOCAB_PATH = DATA_DIR / "vocab" / "vocab.json"
SCALE_DIR = DATA_DIR / "inserted_en_scale"
TRAIN_VOCAB_OUT = DATA_DIR / "vocab" / "train_vocab_en_scale.json"


def _load_npz(path: Path) -> tuple[list[np.ndarray], list[dict]]:
    """Load a ``_save_npz``-style npz+json pair (flat waveforms + offsets)."""
    blob = np.load(path.with_suffix(".npz"))
    flat, offsets = blob["waveforms"], blob["offsets"]
    waveforms = [flat[o:(offsets[i + 1] if i + 1 < len(offsets) else flat.size)]
                 for i, o in enumerate(offsets)]
    with open(path.with_suffix(".json"), encoding="utf-8") as f:
        items = json.load(f)
    return waveforms, items


def _save_npz(path: Path, waveforms: list[np.ndarray], items: list[dict]) -> None:
    """Save variable-length waveforms + meta as npz+json."""
    offsets, cursor, parts = [], 0, []
    for w in waveforms:
        w = np.asarray(w, dtype=np.float32).reshape(-1)
        offsets.append(cursor)
        parts.append(w)
        cursor += w.size
    flat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), waveforms=flat,
                        offsets=np.asarray(offsets, dtype=np.int64))
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)


def _crop(background: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Seeded fixed-length crop (zero-pad when too short)."""
    need = int(seconds * SAMPLE_RATE)
    if background.size >= need:
        hi = background.size - need
        start = int(rng.integers(0, hi + 1)) if hi > 0 else 0
        return background[start:start + need]
    return np.pad(background, (0, need - background.size))


def build_train_vocab(vocab: dict) -> list[str]:
    """Expanded EN train hotword vocab, asserted disjoint from eval targets.

    Args:
        vocab: rare5k vocab dict (core / distractors / rare_pool / blocks / nm_map).

    Returns:
        Sorted list of train-vocab words (gate/e2e excluded).
    """
    core = vocab["core"]
    gate = {core[i] for i in vocab["blocks"]["gate"]}
    e2e = {core[i] for i in vocab["blocks"]["e2e"]}
    train_block = {core[i] for i in vocab["blocks"]["train"]}
    rp = set(vocab.get("rare_pool", []))
    dist = set(vocab.get("distractors", []))
    nm_variants: set[str] = set()
    for vs in vocab.get("nm_variants", {}).values():
        if isinstance(vs, (list, set, tuple)):
            nm_variants |= {w for w in vs}
        elif isinstance(vs, str):
            nm_variants.add(vs)
    vocab_set = (rp - gate - e2e) | dist | train_block | (nm_variants - gate - e2e)
    # HARD isolation assertions (eval targets must never be train positives).
    leak_gate = vocab_set & gate
    leak_e2e = vocab_set & e2e
    assert not leak_gate, f"train vocab leaks GATE block: {sorted(leak_gate)[:5]}"
    assert not leak_e2e, f"train vocab leaks E2E block: {sorted(leak_e2e)[:5]}"
    return sorted(vocab_set)


def stage_vocab(_: argparse.Namespace) -> int:
    """Write the expanded train-vocab manifest (with isolation assertions)."""
    vocab = read_json(VOCAB_PATH)
    tv = build_train_vocab(vocab)
    # TTS coverage check (piper_cache).
    rendered = set()
    for f in PIPER_CACHE.glob("*.npy"):
        parts = f.stem.split("__")
        if len(parts) >= 2:
            rendered.add(parts[1].lower())
    covered = [w for w in tv if w.lower() in rendered]
    write_json(TRAIN_VOCAB_OUT, {
        "n": len(tv), "words": tv,
        "n_tts_rendered": len(covered),
        "source": "rare_pool(-gate/e2e) + distractors + train_block + nm_variants",
    })
    log(f"vocab: train_vocab={len(tv)} words, tts_rendered={len(covered)} "
        f"(gate/e2e disjoint: OK) -> {TRAIN_VOCAB_OUT}")
    return 0


def stage_gen_insert(args: argparse.Namespace) -> int:
    """Generate in-context insertion items over the expanded train vocab."""
    n_items = args.n_items
    seed = args.seed
    vocab = read_json(VOCAB_PATH)
    train_vocab = read_json(TRAIN_VOCAB_OUT)["words"]
    nm_map = vocab.get("nm_map", {})
    bg_waves, bg_items = _load_npz(DATA_DIR / "segments" / "train")
    log(f"gen-insert: {n_items} items over {len(train_vocab)} words; "
        f"{len(bg_waves)} background segments")
    backends = {v: make_backend(v, PIPER_CACHE, PIPER_MODELS) for v in VOICES_TRAIN}
    rng = np.random.default_rng(seed)
    out = SCALE_DIR / "train"
    waves, items = [], []
    t0 = time.time()
    # ensure renderings exist for every train word (idempotent; cache-hit mostly)
    for v in VOICES_TRAIN:
        rep = backends[v].synthesize_many(train_vocab)
        if rep["n_failed"]:
            log(f"  tts[{v}] fill failed: {rep['n_failed']} {rep['failed'][:5]}")
    for i in range(n_items):
        seg_i = int(rng.integers(0, len(bg_waves)))
        crop = _crop(bg_waves[seg_i], SEGMENT_SECONDS, rng)
        word = train_vocab[i % len(train_vocab)]
        nm = nm_map.get(word)
        if nm == word:
            nm = None
        voice = VOICES_TRAIN[i % len(VOICES_TRAIN)]
        pipeline = InsertionPipeline(
            sample_rate=SAMPLE_RATE, snr_db=(5.0, 25.0),
            speed_perturb_range=(0.9, 1.1), rir_prob=0.3,
            rng=np.random.default_rng(seed + 100000 + i),
        )
        res = pipeline.insert_utterance(crop, word, nm, backends[voice])
        pos = next((o for o in res.occurrences if o.kind == "pos"), None)
        items.append({
            "seg_id": bg_items[seg_i]["id"], "text": bg_items[seg_i]["text"],
            "word": word, "nm_word": nm, "voice": voice, "inserted": True,
            "pos_span_s": [pos.start_s, pos.end_s] if pos else None,
            "nm_span_s": next((o.start_s for o in res.occurrences
                               if o.kind == "near_miss"), None),
            "cross_tts": False, "meta": res.meta,
        })
        waves.append(res.audio)
        if (i + 1) % 1000 == 0:
            log(f"  gen-insert {i + 1}/{n_items} ({time.time() - t0:.0f}s)")
    _save_npz(out, waves, items)
    n_span = sum(1 for it in items if it.get("pos_span_s"))
    log(f"gen-insert: wrote {len(waves)} items ({n_span} with pos span) "
        f"in {time.time() - t0:.0f}s -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="vocab", choices=("vocab", "gen-insert", "all"))
    ap.add_argument("--n-items", type=int, default=9400)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    SCALE_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        stage_vocab(args)
        stage_gen_insert(args)
    elif args.stage == "vocab":
        stage_vocab(args)
    elif args.stage == "gen-insert":
        stage_gen_insert(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())