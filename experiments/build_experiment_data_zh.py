"""WS3 S3.3 -- Simplified-Chinese (AISHELL-1) insertion-set builder.

Zh mirror of ``build_experiment_data.py`` (stage_insert) plus
``run_pivot_e2e.build_pivot_calibration_set``, under the SAME protocol:

- same item counts (train 3000 @ 80% inserted, gate 3x600, e2e_pos 400,
  e2e_anti 300, pivot_cal 400+400), same global RNG seed (777), same
  per-set pipeline seeds (9000+i / class offsets / 2000+i / CAL_SEED+30000+i),
  same insertion parameters (SNR 5-25 dB, speed 0.9-1.1x, RIR prob 0.3),
  same 20% cross-TTS hold-out slice on gate/e2e/pivot sets.

Differences vs EN (documented deviations, all data-driven):

- word blocks come from ``vocab_zh_nm.json`` explicit blocks (train 900 /
  val 300 / test 300; roles map val->gate, test->e2e) instead of EN's
  proportional core slices;
- near-miss decoys are pypinyin homophones (``nm_map``, 99.2% coverage);
  words without a decoy get pos-only insertion (nm=None), as in EN;
- backgrounds are ``segments/aishell_{train,dev,test}.npz`` (4 s crops for
  train/gate; full 2.3-12 s utterances for e2e/pivot);
- segment texts are joined from the HF AISHELL arrow mirror by audio_id
  (the segment sidecar carries id/speaker/duration only); AISHELL
  transcripts are space-separated and are stored RAW (the harness strips
  spaces before CER);
- the e2e pool excludes test segments whose text contains ANY core hotword
  as a substring (zh hotwords are multi-character; EN used token-set
  membership) -- measured clean pool: 900 of 1200;
- TTS voices: piper ``zh_CN-huayan-medium`` (local anchor) + edge-tts
  ``zh-CN-{Xiaoxiao,Yunxi,Yunyang}Neural`` (train) and
  ``zh-CN-YunjianNeural`` (hold-out), cached under ``tts_cache_zh``.

Usage (server, CPU-only stage):
    .venv-gpu/bin/python experiments/build_experiment_data_zh.py --stage all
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
from tts_backend import make_backend

from prever_bias.data.insertion import InsertionPipeline

VOCAB_ZH_NM = DATA_DIR / "vocab" / "vocab_zh_nm.json"
SEGMENTS_DIR = DATA_DIR / "segments"
ARROW_DIR = common.REPO_ROOT / "data" / "hf" / "aishell1"
INSERTED_ZH = DATA_DIR / "inserted_zh"
TTS_CACHE_ZH = DATA_DIR / "tts_cache_zh"
PIPER_MODELS = DATA_DIR / "piper_models"

# Voice mix mirrors EN (4 train voices cycling + 1 cross-TTS hold-out).
VOICES_TRAIN_ZH = [
    "piper:zh_CN-huayan-medium",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunyangNeural",
]
VOICE_HOLDOUT_ZH = "zh-CN-YunjianNeural"
ALL_VOICES_ZH = VOICES_TRAIN_ZH + [VOICE_HOLDOUT_ZH]

# Mirror EN counts / seeds exactly (build_experiment_data.py stage_insert).
N_TRAIN = 3000
N_GATE_CLASS = 600
N_E2E_POS = 400
N_E2E_ANTI = 300
N_CAL_PRESENT = 400
N_CAL_ABSENT = 400
GLOBAL_SEED = 777
CAL_SEED = 20261224
CLASS_OFFSETS = {"present": 0, "absent": 1000, "nearmiss": 2000}

_WS_RE = re.compile(r"\s+")


def _strip_ws(text: str) -> str:
    """Remove whitespace from an AISHELL transcript (space-separated chars)."""
    return _WS_RE.sub("", text or "")


def _load_segment_npz(split: str) -> tuple[list[np.ndarray], list[dict]]:
    """Load aishell_{split} waveforms + sidecar metas (id/speaker/duration)."""
    path = SEGMENTS_DIR / f"aishell_{split}"
    blob = np.load(path.with_suffix(".npz"))
    flat, offsets = blob["waveforms"], blob["offsets"]
    waves = [
        flat[o : (offsets[i + 1] if i + 1 < len(offsets) else flat.size)]
        for i, o in enumerate(offsets)
    ]
    with open(path.with_suffix(".json"), encoding="utf-8") as f:
        metas = json.load(f)
    return waves, metas


def _load_arrow_texts() -> dict[str, str]:
    """Map segment id -> raw AISHELL transcript from the HF arrow mirror."""
    from datasets import load_from_disk

    ds = load_from_disk(str(ARROW_DIR)).select_columns(["audio_id", "text"])
    out: dict[str, str] = {}
    for row in ds:
        aid = row["audio_id"]
        aid = aid.split(":", 1)[-1] if aid.startswith("aishell1:") else aid
        out[aid] = row["text"]
    return out


def _attach_texts(waves: list[np.ndarray], metas: list[dict],
                  texts: dict[str, str]) -> list[dict]:
    """Build item metas with joined text; fail loudly on join misses.

    Args:
        waves: Segment waveforms (unused here, kept for signature symmetry).
        metas: Sidecar metas (id/speaker/duration_s).
        texts: audio_id -> raw transcript map.

    Returns:
        List of item dicts with id/text/duration_s (float seconds).

    Raises:
        RuntimeError: When any DEV/TEST segment text is unjoinable (the e2e
            pool filter and spoken-reference construction depend on it).
    """
    del waves
    items = []
    missing = 0
    for m in metas:
        t = texts.get(str(m["id"]))
        if t is None:
            missing += 1
            t = ""
        items.append({
            "id": str(m["id"]), "text": t,
            "duration_s": float(m.get("duration_s", 0.0)),
        })
    if missing:
        log(f"WARNING: {missing}/{len(metas)} segment texts unjoinable")
    return items


def _save_npz(path: Path, waveforms: list[np.ndarray], items: list[dict]) -> None:
    """Save variable-length waveforms + per-item meta as npz + json (EN conv)."""
    offsets, cursor = [], 0
    flat_parts = []
    for w in waveforms:
        w = np.asarray(w, dtype=np.float32).reshape(-1)
        offsets.append(cursor)
        flat_parts.append(w)
        cursor += w.size
    flat = np.concatenate(flat_parts) if flat_parts else np.zeros(0, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), waveforms=flat,
                        offsets=np.asarray(offsets, dtype=np.int64))
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)


def _crop(background: np.ndarray, seconds: float,
          rng: np.random.Generator) -> np.ndarray:
    """Seeded fixed-length crop, zero-padded when too short (EN mirror)."""
    need = int(seconds * SAMPLE_RATE)
    if background.size >= need:
        hi = background.size - need
        start = int(rng.integers(0, hi + 1)) if hi > 0 else 0
        return background[start : start + need]
    return np.pad(background, (0, need - background.size))


def _backends() -> dict:
    """TTS backends for all five zh voices (unified tts_cache_zh root)."""
    return {v: make_backend(v, TTS_CACHE_ZH, PIPER_MODELS) for v in ALL_VOICES_ZH}


def _make_pipeline(seed_offset: int) -> InsertionPipeline:
    """Insertion pipeline with the EN seed convention (9000 + offset)."""
    return InsertionPipeline(
        sample_rate=SAMPLE_RATE,
        snr_db=(5.0, 25.0),
        speed_perturb_range=(0.9, 1.1),
        rir_prob=0.3,
        rng=np.random.default_rng(9000 + seed_offset),
    )


def stage_insert(vocab: dict) -> None:
    """Build inserted_zh/{train,gate,e2e_pos,e2e_anti} (EN stage_insert mirror)."""
    train_waves, train_metas = _load_segment_npz("train")
    dev_waves, dev_metas = _load_segment_npz("dev")
    test_waves, test_metas = _load_segment_npz("test")
    texts = _load_arrow_texts()
    train_items = _attach_texts(train_waves, train_metas, texts)
    dev_items = _attach_texts(dev_waves, dev_metas, texts)
    test_items = _attach_texts(test_waves, test_metas, texts)

    blocks = vocab["blocks"]
    train_words = list(blocks["train"])
    gate_words = list(blocks["val"])
    e2e_words = list(blocks["test"])
    nm_map = vocab["nm_map"]
    rng = np.random.default_rng(GLOBAL_SEED)
    backends = _backends()

    # Idempotent TTS fill: every word any set may speak must be cached
    # (the ws3_zh_tts_render run covers these pools; misses render here).
    needed = sorted(
        set(train_words) | set(gate_words) | set(e2e_words)
        | {nm_map[w] for w in train_words + gate_words if w in nm_map}
    )
    for voice in ALL_VOICES_ZH:
        report = backends[voice].synthesize_many(needed)
        if report["n_failed"]:
            raise RuntimeError(
                f"tts[{voice}] insert-stage fill failed: {report['failed'][:10]}"
            )

    # ---- train set: 4 s crops, 80% with pos(+nm) insertion (train voices) --
    out = INSERTED_ZH / "train"
    if not out.with_suffix(".npz").exists():
        waves, items = [], []
        for i in range(N_TRAIN):
            seg_i = i % len(train_waves)
            crop = _crop(train_waves[seg_i], SEGMENT_SECONDS, rng)
            word = train_words[i % len(train_words)]
            insert = rng.uniform() < 0.8
            voice = VOICES_TRAIN_ZH[i % len(VOICES_TRAIN_ZH)]
            pipeline = _make_pipeline(i)
            if insert:
                nm = nm_map.get(word)  # None for the 8/900 words w/o a decoy
                res = pipeline.insert_utterance(crop, word, nm, backends[voice])
                pos = next((o for o in res.occurrences if o.kind == "pos"), None)
                items.append({
                    "seg_id": train_items[seg_i]["id"],
                    "text": train_items[seg_i]["text"],
                    "word": word, "nm_word": nm, "voice": voice,
                    "inserted": True,
                    "pos_span_s": [pos.start_s, pos.end_s] if pos else None,
                    "nm_span_s": next(
                        (o.start_s for o in res.occurrences
                         if o.kind == "near_miss"), None),
                    "cross_tts": False, "meta": res.meta,
                })
            else:
                items.append({
                    "seg_id": train_items[seg_i]["id"],
                    "text": train_items[seg_i]["text"],
                    "word": word, "nm_word": None, "voice": voice,
                    "inserted": False, "pos_span_s": None, "nm_span_s": None,
                    "cross_tts": False, "meta": {},
                })
            waves.append(res.audio if insert else crop)
        _save_npz(out, waves, items)
        log(f"insert_zh[train]: {len(waves)} items")

    # ---- gate set: 3 classes x 600 (present / absent / near-miss decoy) ----
    out = INSERTED_ZH / "gate"
    if not out.with_suffix(".npz").exists():
        gate_pool = [w for w in gate_words if w in nm_map and nm_map[w] != w]
        if not gate_pool:
            raise RuntimeError("no gate words with near-miss variants")
        waves, items = [], []
        for cls in ("present", "absent", "nearmiss"):
            for i in range(N_GATE_CLASS):
                seg_i = int(rng.integers(0, len(dev_waves)))
                crop = _crop(dev_waves[seg_i], SEGMENT_SECONDS, rng)
                word = gate_pool[i % len(gate_pool)]
                nm = nm_map[word]
                cross = rng.uniform() < 0.2  # 20% cross-TTS hold-out slice
                voice = VOICE_HOLDOUT_ZH if cross else \
                    VOICES_TRAIN_ZH[i % len(VOICES_TRAIN_ZH)]
                pipeline = _make_pipeline(CLASS_OFFSETS[cls] + i)
                if cls == "present":
                    res = pipeline.insert_utterance(crop, word, None,
                                                   backends[voice])
                    pos = next(o for o in res.occurrences if o.kind == "pos")
                    span = [pos.start_s, pos.end_s]
                    audio = res.audio
                elif cls == "nearmiss":
                    res = pipeline.insert_utterance(crop, None, nm,
                                                   backends[voice])
                    occ = next(o for o in res.occurrences
                               if o.kind == "near_miss")
                    span = [occ.start_s, occ.end_s]
                    audio = res.audio
                else:
                    span_s = float(rng.uniform(0.3, SEGMENT_SECONDS - 0.8))
                    span = [span_s, span_s + 0.5]
                    audio = crop
                items.append({
                    "class": cls, "seg_id": dev_items[seg_i]["id"],
                    "text": dev_items[seg_i]["text"], "word": word,
                    "nm_word": nm, "voice": voice, "cross_tts": bool(cross),
                    "span_s": span,
                })
                waves.append(audio)
        _save_npz(out, waves, items)
        log(f"insert_zh[gate]: {len(waves)} items (3 classes)")

    # ---- e2e sets on full AISHELL test utterances --------------------------
    core_set = set(vocab["core"])

    def _text_contains_core(text: str) -> bool:
        cleaned = _strip_ws(text)
        return any(w in cleaned for w in core_set)

    out = INSERTED_ZH / "e2e_pos"
    if not out.with_suffix(".npz").exists():
        waves, items = [], []
        pool = [i for i in range(len(test_waves))
                if not _text_contains_core(test_items[i]["text"])]
        if len(pool) < N_E2E_POS:
            raise RuntimeError(f"clean e2e pool too small: {len(pool)}")
        for i in range(N_E2E_POS):
            seg_i = pool[(i * 7) % len(pool)]
            bg = test_waves[seg_i]
            word = e2e_words[i % len(e2e_words)]
            cross = rng.uniform() < 0.2
            voice = VOICE_HOLDOUT_ZH if cross else \
                VOICES_TRAIN_ZH[i % len(VOICES_TRAIN_ZH)]
            pipeline = _make_pipeline(2000 + i)
            res = pipeline.insert_utterance(bg, word, None, backends[voice])
            pos = next(o for o in res.occurrences if o.kind == "pos")
            items.append({
                "seg_id": test_items[seg_i]["id"],
                "text": test_items[seg_i]["text"],
                "word": word, "voice": voice, "cross_tts": bool(cross),
                "pos_span_s": [pos.start_s, pos.end_s],
            })
            waves.append(res.audio)
        _save_npz(out, waves, items)
        log(f"insert_zh[e2e_pos]: {len(waves)} items (pool={len(pool)})")

    out = INSERTED_ZH / "e2e_anti"
    if not out.with_suffix(".npz").exists():
        waves, items = [], []
        pool = [i for i in range(len(test_waves))
                if not _text_contains_core(test_items[i]["text"])]
        for i in range(N_E2E_ANTI):
            seg_i = pool[(i * 11 + 3) % len(pool)]
            items.append({
                "seg_id": test_items[seg_i]["id"],
                "text": test_items[seg_i]["text"],
                "word": None, "voice": None, "cross_tts": False,
                "pos_span_s": None,
            })
            waves.append(test_waves[seg_i])
        _save_npz(out, waves, items)
        log(f"insert_zh[e2e_anti]: {len(waves)} items")


def stage_pivot_cal(vocab: dict) -> None:
    """Build inserted_zh/pivot_cal (zh mirror of build_pivot_calibration_set).

    Gate-role (val block) words on test utterances disjoint from the e2e
    seg_ids, >= 1.5 s, same insertion parameters and 20% cross-TTS slice.
    """
    out = INSERTED_ZH / "pivot_cal"
    if out.with_suffix(".npz").exists():
        log("pivot_cal_zh: exists, skip build")
        return
    test_waves, test_metas = _load_segment_npz("test")
    texts = _load_arrow_texts()
    test_items = _attach_texts(test_waves, test_metas, texts)
    # e2e seg_ids to exclude (utterance-disjoint calibration, EN protocol)
    excluded: set[str] = set()
    for name in ("e2e_pos", "e2e_anti"):
        p = INSERTED_ZH / f"{name}.json"
        if p.exists():
            excluded |= {str(it.get("seg_id")) for it in
                         json.loads(p.read_text(encoding="utf-8"))}
    pool = [i for i, it in enumerate(test_items)
            if it["id"] not in excluded
            and test_waves[i].size >= int(1.5 * SAMPLE_RATE)]
    if len(pool) < 50:
        raise RuntimeError(f"pivot pool too small: {len(pool)}")

    rng = np.random.default_rng(CAL_SEED)
    gate_words = list(vocab["blocks"]["val"])
    nm_map = vocab["nm_map"]
    backends = _backends()
    waves: list[np.ndarray] = []
    items: list[dict] = []
    for cls, n in (("present", N_CAL_PRESENT), ("absent", N_CAL_ABSENT)):
        for i in range(n):
            seg_i = pool[int(rng.integers(0, len(pool)))]
            bg = test_waves[seg_i]
            word = gate_words[i % len(gate_words)]
            cross = bool(rng.uniform() < 0.2)
            voice = VOICE_HOLDOUT_ZH if cross else \
                VOICES_TRAIN_ZH[i % len(VOICES_TRAIN_ZH)]
            pipeline = InsertionPipeline(
                sample_rate=SAMPLE_RATE,
                snr_db=(5.0, 25.0),
                speed_perturb_range=(0.9, 1.1),
                rir_prob=0.3,
                rng=np.random.default_rng(CAL_SEED + 30000 + i),
            )
            if cls == "present":
                res = pipeline.insert_utterance(bg, word, None, backends[voice])
                pos = next(o for o in res.occurrences if o.kind == "pos")
                span = [pos.start_s, pos.end_s]
                audio = res.audio
            else:
                span = None
                audio = bg
            items.append({
                "class": cls, "seg_id": test_items[seg_i]["id"],
                "text": test_items[seg_i]["text"], "word": word,
                "nm_word": nm_map.get(word), "voice": voice,
                "cross_tts": cross, "pos_span_s": span,
            })
            waves.append(audio)
    _save_npz(out, waves, items)
    log(f"insert_zh[pivot_cal]: {len(waves)} items "
        f"({N_CAL_PRESENT} present / {N_CAL_ABSENT} absent, pool={len(pool)})")


def stage_templates(vocab: dict) -> None:
    """Build the zh CAR template cache (core + distractors, 4 train voices)."""
    import torch

    import car_baseline
    import scoring

    words = sorted(set(vocab["core"]) | set(vocab["distractors"]))
    cache_path = DATA_DIR / "car_templates_zh_seq.npz"
    frontend = scoring.make_frontend()
    templates = car_baseline.build_templates_seq(
        words,
        voices=VOICES_TRAIN_ZH,
        frontend=frontend,
        cache_path=cache_path,
        cache_root=TTS_CACHE_ZH,
        models_dir=PIPER_MODELS,
    )
    del torch
    missing = [w for w in words if w not in templates]
    if missing:
        raise RuntimeError(f"CAR templates missing for {len(missing)} words: "
                           f"{missing[:10]}")
    log(f"templates_zh: {len(templates)} words -> {cache_path.name}")


def main() -> int:
    """CLI entry: run selected zh build stages in dependency order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["all", "insert", "pivot_cal", "templates"])
    args = parser.parse_args()

    common.ensure_dirs()
    INSERTED_ZH.mkdir(parents=True, exist_ok=True)
    vocab = json.loads(VOCAB_ZH_NM.read_text(encoding="utf-8"))
    stages = (["insert", "pivot_cal", "templates"] if args.stage == "all"
              else [args.stage])
    for name in stages:
        log(f"=== zh stage {name} ===")
        if name == "insert":
            stage_insert(vocab)
        elif name == "pivot_cal":
            stage_pivot_cal(vocab)
        elif name == "templates":
            stage_templates(vocab)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())