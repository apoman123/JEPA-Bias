"""Experiment B: present-vs-nearmiss training data (Mode B data-limitation test).

Phase 1a (``outputs/experiments/verifier_p1_improved/gate2_results.json``)
trained the discriminative head on present-vs-ABSENT negatives: its 578
negatives are non-inserted crops containing NO w' audio, so the head never
saw real near-miss audio and the gate present-vs-nearmiss AUC stayed at
0.4967 (random). This stage builds CLEAN train-block sets that mirror the
gate-set constructions exactly (:func:`build_experiment_data.stage_insert`),
so the head can finally be trained on "is w present?" vs "is its near-miss
w' present?" over REAL w'-inserted audio:

- present items : ``insert_utterance(crop, w, None)``   -> audio contains
  ONLY w; candidate span = the pos occurrence; ``presence_label = 1``.
- nearmiss items: ``insert_utterance(crop, None, w')``  -> audio contains
  ONLY w'; the query word stays w (w' is a near-miss OF w); the candidate
  span anchors at the w' occurrence -- exactly how the gate near-miss class
  is scored -- ``presence_label = 0``.
- absent items  : crop unchanged (no insertion); no recorded span (training
  builds a synthetic random window via ``sample_negative_span_s``, same as
  Phase 1a); ``presence_label = 0`` -- side-by-side baseline negatives.

Train-block words only (core[0:300], disjoint from the gate block
core[300:400]): gate words are NEVER inserted here (leakage guard).

Outputs (npz + json pairs under ``experiments/data/inserted/``, compatible
with ``scoring.load_set`` / ``scoring.rebuild_result`` /
``scoring.build_training_batches``):

- ``train_nm``      present + nearmiss items  (Experiment B main training set)
- ``train_nm_abs``  present + absent items    (clean absent-negative baseline)

Meta-field conventions (nearmiss items): ``pos_span_s`` carries the
decoy w' occurrence span (the candidate-window anchor), ``nm_span_s`` is
None, and ``class``/``presence_label`` document that the QUERY word w is
NOT present in the audio -- ``build_training_batches`` consumes these via
the explicit-``presence_label`` path.

Usage:
    python experiments/build_train_nm.py [--n-per-class 1000] [--seed 20261221]
        [--prefix S] [--force]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, SAMPLE_RATE, SEGMENT_SECONDS, log
from build_experiment_data import (
    BLOCK,
    PIPER_CACHE,
    PIPER_MODELS,
    VOICES_TRAIN,
    _crop,
    _load_npz,
    _save_npz,
)
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p
from diagnose_modeb import phoneme_ed
from tts_backend import make_backend

from prever_bias.data.insertion import InsertionPipeline

# Pipeline perturbations identical to build_experiment_data.stage_insert
# (SNR 5-25 dB, speed 0.9-1.1, RIR prob 0.3); RNG offset base kept distinct
# from the 9000+i streams of the existing sets.
PIPELINE_SEED_BASE = 9500


def _make_pipeline(seed_offset: int) -> InsertionPipeline:
    """Build an InsertionPipeline with the stage_insert perturbation recipe.

    Args:
        seed_offset: Per-item RNG offset (deterministic per item).

    Returns:
        Configured InsertionPipeline (SNR 5-25 dB, speed 0.9-1.1, RIR 0.3).
    """
    return InsertionPipeline(
        sample_rate=SAMPLE_RATE,
        snr_db=(5.0, 25.0),
        speed_perturb_range=(0.9, 1.1),
        rir_prob=0.3,
        rng=np.random.default_rng(PIPELINE_SEED_BASE + seed_offset),
    )


def train_nm_pool(vocab: dict) -> list[str]:
    """Return train-block words that have a real near-miss variant.

    Mirrors the gate-set pool filter (``nm_map[w] exists and != w``) but
    restricted to the TRAIN block (core[0:300]) -- gate words are excluded
    by construction so the held-out evaluation never leaks into training.

    Args:
        vocab: Experiment vocab dict (core / nm_map / blocks).

    Returns:
        Sorted-agnostic list of train-block words with a near-miss variant.

    Raises:
        RuntimeError: When no train-block word has a near-miss variant.
    """
    lo, hi = BLOCK["train"]
    nm_map = vocab.get("nm_map", {})
    pool = [w for w in vocab["core"][lo:hi] if nm_map.get(w) and nm_map[w] != w]
    if not pool:
        raise RuntimeError("no train-block words with near-miss variants")
    return pool


def build_sets(
    n_per_class: int,
    seed: int,
    prefix: str = "",
    force: bool = False,
) -> dict:
    """Build the experiment-B present/nearmiss (+absent baseline) training sets.

    Draws independent 4 s crops from the train background pool (one per
    item, mirroring the gate construction), cycles train-block words and
    the 4 train voices, and inserts exactly one word per item:

    - present : ONLY w  (span = pos occurrence, label 1);
    - nearmiss: ONLY w' (span = w' occurrence, query stays w, label 0);
    - absent  : nothing (no span, label 0; synthetic window at train time).

    Args:
        n_per_class: Items per class (present / nearmiss / absent).
        seed: RNG seed for crop selection and voice/word cycling.
        prefix: Optional filename prefix (smoke tests).
        force: Overwrite existing outputs instead of skipping.

    Returns:
        Summary dict (counts, ED histogram, params) also written to disk.
    """
    out_nm = DATA_DIR / "inserted" / f"{prefix}train_nm"
    out_abs = DATA_DIR / "inserted" / f"{prefix}train_nm_abs"
    if (
        not force
        and out_nm.with_suffix(".npz").exists()
        and out_abs.with_suffix(".npz").exists()
    ):
        log(f"build_train_nm: {out_nm.name}/{out_abs.name} exist, skip (--force to rebuild)")
        return {"skipped": True}

    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    nm_map = vocab["nm_map"]
    pool = train_nm_pool(vocab)
    log(f"train_nm pool: {len(pool)} train-block words with near-miss variants")

    train_waveforms, train_seg_items = _load_npz(DATA_DIR / "segments" / "train")
    rng = np.random.default_rng(seed)
    backends = {v: make_backend(v, PIPER_CACHE, PIPER_MODELS) for v in VOICES_TRAIN}

    # Ensure every word any set will insert is rendered (disk-cached; these
    # were pre-rendered by stage_tts / stage_insert, so this is all hits).
    needed = sorted(set(pool) | {nm_map[w] for w in pool})
    for voice in VOICES_TRAIN:
        report = backends[voice].synthesize_many(needed)
        if report["n_failed"]:
            log(f"tts[{voice}] train_nm fill failed: {report['failed'][:10]}")

    present_waves: list[np.ndarray] = []
    present_items: list[dict] = []
    nm_waves: list[np.ndarray] = []
    nm_items: list[dict] = []
    abs_waves: list[np.ndarray] = []
    abs_items: list[dict] = []

    for i in range(n_per_class):
        word = pool[i % len(pool)]
        nm = nm_map[word]
        voice = VOICES_TRAIN[i % len(VOICES_TRAIN)]

        # ---- present: insert ONLY w (mirror gate 'present' class) --------
        seg_i = int(rng.integers(0, len(train_waveforms)))
        crop = _crop(train_waveforms[seg_i], SEGMENT_SECONDS, rng)
        seg = train_seg_items[seg_i]
        res = _make_pipeline(i).insert_utterance(crop, word, None, backends[voice])
        pos = next(o for o in res.occurrences if o.kind == "pos")
        present_waves.append(res.audio)
        present_items.append({
            "seg_id": seg["id"], "text": seg["text"],
            "word": word, "nm_word": nm, "voice": voice,
            "inserted": True, "class": "present", "presence_label": 1,
            "pos_span_s": [pos.start_s, pos.end_s], "nm_span_s": None,
            "cross_tts": False, "meta": res.meta,
        })

        # ---- nearmiss: insert ONLY w'; query word stays w ----------------
        # (mirror gate 'nearmiss' class exactly: span = the w' occurrence)
        seg_i = int(rng.integers(0, len(train_waveforms)))
        crop = _crop(train_waveforms[seg_i], SEGMENT_SECONDS, rng)
        seg = train_seg_items[seg_i]
        res = _make_pipeline(n_per_class + i).insert_utterance(
            crop, None, nm, backends[voice]
        )
        occ = next(o for o in res.occurrences if o.kind == "near_miss")
        nm_waves.append(res.audio)
        nm_items.append({
            "seg_id": seg["id"], "text": seg["text"],
            "word": word, "nm_word": nm, "voice": voice,
            "inserted": True, "class": "nearmiss", "presence_label": 0,
            # pos_span_s carries the DECOY w' occurrence span: the candidate
            # window anchors here (the query w is NOT in the audio).
            "pos_span_s": [occ.start_s, occ.end_s], "nm_span_s": None,
            "span_is_decoy": True,
            "cross_tts": False, "meta": res.meta,
        })

        # ---- absent: no insertion (baseline negatives; synthetic span) ---
        seg_i = int(rng.integers(0, len(train_waveforms)))
        crop = _crop(train_waveforms[seg_i], SEGMENT_SECONDS, rng)
        seg = train_seg_items[seg_i]
        abs_waves.append(crop)
        abs_items.append({
            "seg_id": seg["id"], "text": seg["text"],
            "word": word, "nm_word": nm, "voice": voice,
            "inserted": False, "class": "absent", "presence_label": 0,
            "pos_span_s": None, "nm_span_s": None,
            "cross_tts": False, "meta": {},
        })

    _save_npz(out_nm, present_waves + nm_waves, present_items + nm_items)
    _save_npz(out_abs, present_waves + abs_waves, present_items + abs_items)

    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    ed_hist = Counter(
        phoneme_ed(list(g2p(w)), list(g2p(nm_map[w]))) for w in pool
    )
    summary = {
        "n_per_class": n_per_class,
        "seed": seed,
        "prefix": prefix,
        "sets": {
            "train_nm": {"present": len(present_items), "nearmiss": len(nm_items)},
            "train_nm_abs": {"present": len(present_items), "absent": len(abs_items)},
        },
        "n_pool_words": len(pool),
        "ed_hist_pool": dict(sorted(ed_hist.items())),
        "voices": VOICES_TRAIN,
        "segment_seconds": SEGMENT_SECONDS,
        "pipeline": {"snr_db": [5.0, 25.0], "speed": [0.9, 1.1], "rir_prob": 0.3},
        "note": (
            "present=ONLY w inserted (span=pos occ, label 1); "
            "nearmiss=ONLY w' inserted (pos_span_s anchors at the w' occ, "
            "query stays w, label 0); absent=no insertion (label 0, "
            "synthetic span at train time)."
        ),
    }
    common.write_json(DATA_DIR / "inserted" / f"{prefix}train_nm_summary.json", summary)
    log(
        f"build_train_nm: train_nm={len(present_items)}+{len(nm_items)} "
        f"train_nm_abs={len(present_items)}+{len(abs_items)} "
        f"ed_hist={dict(sorted(ed_hist.items()))}"
    )
    return summary


def main() -> int:
    """CLI entry: build the experiment-B training sets.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=1000,
                        help="Items per class (present / nearmiss / absent)")
    parser.add_argument("--seed", type=int, default=20261221,
                        help="RNG seed for crop selection / cycling")
    parser.add_argument("--prefix", type=str, default="",
                        help="Optional filename prefix (smoke tests)")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if the outputs already exist")
    args = parser.parse_args()

    common.ensure_dirs()
    with common.Timer() as t:
        build_sets(args.n_per_class, args.seed, args.prefix, args.force)
    log(f"build_train_nm: done in {t.elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())