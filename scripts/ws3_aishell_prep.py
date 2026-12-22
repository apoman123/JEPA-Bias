#!/usr/bin/env python3
"""WS3 S3.2 — AISHELL-1 (Mandarin, Simplified Chinese) data preparation.

Stages (run on the server after ``scripts/ws3_aishell_download.sh``):

- ``verify``   Integrity + format audit of the extracted OpenSLR-33 tree:
               per-split utterance/speaker counts vs the AISHELL-1 paper
               (train 120,098/340 spk, dev 14,326/40 spk, test 7,176/20 spk),
               transcript<->wav coverage, and a 16 kHz mono 16-bit header
               scan of every wav. Writes ``verify_report.json``.
- ``convert``  Decode + resample (target 16 kHz mono, the project standard)
               into the repo's unified HF-arrow schema at ``data/hf/aishell1/``
               (same layout/stats convention as ``scripts/download_datasets.py``).
- ``segments`` Background segment pools for the biasing/insertion pipeline,
               mirroring the English ``experiments/data/segments/<split>.npz``
               convention under new names ``aishell_<split>`` (no collision):
               train/dev keep utterances >= 4.3 s (4 s verifier crops),
               test keeps <= 12 s; seeded shuffle, EN-matched target sizes.

Split source of truth: the official archive encodes the official train/dev/test
split in its directory structure (``data_aishell/wav/{train,dev,test}/Sxxxx/``)
— verified 2026-12-22 against the HF mirror tarball layout and the wenet/ESPnet
recipes (which grep wav paths for ``wav/train|dev|test``). No external speaker
list is needed, and speaker overlap between splits is impossible by
construction (paper §4: "without speaker overlapping").

Usage:
    python scripts/ws3_aishell_prep.py --stage all
    python scripts/ws3_aishell_prep.py --stage verify
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from prever_bias.data.download import records_to_arrow, wav_bytes_from_array  # noqa: E402

DATA_ROOT = REPO_ROOT / "data"
RAW_DIR = DATA_ROOT / "raw" / "aishell1"
EXTRACTED_DIR = RAW_DIR / "data_aishell"
ARROW_DIR = DATA_ROOT / "hf" / "aishell1"
SEGMENTS_DIR = REPO_ROOT / "experiments" / "data" / "segments"
REPORT_PATH = RAW_DIR / "verify_report.json"

SAMPLE_RATE = 16000
# Paper figures (Bu et al. 2017, arXiv:1709.05522 §4) — expected, not asserted:
# the community-observed wav total is 141,925 (wenet/ESPnet recipes) vs the
# paper's 141,600 transcribed utterances; report both, never fabricate.
EXPECTED_UTTS = {"train": 120_098, "dev": 14_326, "test": 7_176}
EXPECTED_SPEAKERS = {"train": 340, "dev": 40, "test": 20}

UTT_ID_RE = re.compile(r"^[A-Z]+\d+S\d+W\d+$")


def log(msg: str) -> None:
    """Print a timestamped progress line.

    Args:
        msg: Message text.
    """
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# tree discovery
# --------------------------------------------------------------------------

def find_split_dirs() -> dict[str, Path]:
    """Locate the train/dev/test wav directories under the extracted tree.

    The official archive uses ``data_aishell/wav/<split>/Sxxxx/*.wav``; the
    split-name case is matched defensively (train/Train/TRAIN ...).

    Returns:
        Dict mapping canonical split name -> wav directory path.

    Raises:
        FileNotFoundError: When the extracted tree or a split dir is missing.
    """
    wav_root = EXTRACTED_DIR / "wav"
    if not wav_root.is_dir():
        raise FileNotFoundError(
            f"{wav_root} missing — run scripts/ws3_aishell_download.sh first"
        )
    out: dict[str, Path] = {}
    for child in sorted(wav_root.iterdir()):
        if child.is_dir() and child.name.lower() in ("train", "dev", "test"):
            out[child.name.lower()] = child
    missing = {"train", "dev", "test"} - set(out)
    if missing:
        raise FileNotFoundError(f"split dirs missing under {wav_root}: {sorted(missing)}")
    return out


def find_transcript() -> Path:
    """Locate the AISHELL-1 transcript file (v0.8).

    Returns:
        Path to ``aishell_transcript_v0.8.txt`` (or the single transcript file).

    Raises:
        FileNotFoundError: When no transcript file exists under the tree.
    """
    candidates = sorted(EXTRACTED_DIR.rglob("*transcript*.txt"))
    if not candidates:
        raise FileNotFoundError(f"no transcript txt under {EXTRACTED_DIR}")
    return candidates[0]


def parse_transcript(path: Path) -> dict[str, str]:
    """Parse the transcript into ``utt_id -> text``.

    Expected line format (v0.8): ``<UTT_ID> <Simplified-Chinese text>``, e.g.
    ``BAC009S0002W0122 他穿着蓝色外套``. Lines whose first token is not an
    utterance-id-shaped token are skipped (counted, reported honestly).

    Args:
        path: Transcript file.

    Returns:
        Dict utterance id -> reference text (verbatim Simplified Chinese).
    """
    out: dict[str, str] = {}
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and UTT_ID_RE.match(parts[0]):
                out[parts[0]] = parts[1].strip()
            else:
                skipped += 1
    if skipped:
        log(f"transcript: {skipped} lines skipped (unparseable first token)")
    return out


def list_wavs(split_dir: Path) -> list[Path]:
    """List wav files under one split dir, deterministically sorted.

    Args:
        split_dir: Split wav directory (contains ``Sxxxx/`` speaker dirs).

    Returns:
        Sorted list of wav paths.
    """
    return sorted(split_dir.rglob("*.wav"))


def wav_header_info(path: Path) -> tuple[int, int, int]:
    """Read (sample_rate, channels, sample_width) from a wav header.

    Args:
        path: Wav file.

    Returns:
        Tuple (framerate, n_channels, sampwidth_bytes).

    Raises:
        wave.Error: On a non-PCM or malformed wav.
    """
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth()


# --------------------------------------------------------------------------
# stage: verify
# --------------------------------------------------------------------------

def stage_verify() -> dict:
    """Audit the extracted AISHELL-1 tree; write ``verify_report.json``.

    Checks: per-split wav/speaker counts vs paper figures, transcript coverage
    (both directions), and a header scan of every wav for 16 kHz mono 16-bit
    PCM. Duration statistics are computed from headers (no full decode).

    Returns:
        Report dict (also written to ``verify_report.json``).
    """
    split_dirs = find_split_dirs()
    transcript = parse_transcript(find_transcript())
    report: dict = {"transcript_file": str(find_transcript()), "splits": {}}
    all_wavs: set[str] = set()
    for split, split_dir in split_dirs.items():
        wavs = list_wavs(split_dir)
        speakers = {p.parent.name for p in wavs}
        all_wavs.update(p.name for p in wavs)
        fmt_counter: Counter = Counter()
        total_samples = 0
        n_err = 0
        for p in wavs:
            try:
                sr, ch, sw = wav_header_info(p)
                fmt_counter[(sr, ch, sw)] += 1
                with wave.open(str(p), "rb") as w:
                    total_samples += w.getnframes()
            except Exception:  # noqa: BLE001 — count and continue
                n_err += 1
        utt_ids = {p.stem for p in wavs}
        report["splits"][split] = {
            "n_wavs": len(wavs),
            "expected_n_wavs": EXPECTED_UTTS.get(split),
            "n_speakers": len(speakers),
            "expected_n_speakers": EXPECTED_SPEAKERS.get(split),
            "duration_h": round(total_samples / SAMPLE_RATE / 3600.0, 3),
            "formats": {f"{sr}Hz/{ch}ch/{sw}B": n for (sr, ch, sw), n in fmt_counter.items()},
            "n_header_errors": n_err,
            "n_with_transcript": len(utt_ids & set(transcript)),
            "n_without_transcript": len(utt_ids - set(transcript)),
        }
    report["transcript_n_lines"] = len(transcript)
    report["transcript_ids_without_wav"] = len(set(transcript) - all_wavs)
    report["total_wavs"] = len(all_wavs)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"verify report -> {REPORT_PATH}")
    log(json.dumps(report["splits"], ensure_ascii=False, indent=2))
    return report


# --------------------------------------------------------------------------
# stage: convert
# --------------------------------------------------------------------------

def stage_convert(force: bool = False, max_rows: int | None = None) -> dict | None:
    """Convert the extracted tree to the unified HF-arrow schema.

    Decodes every wav to float32 mono, resamples to 16 kHz when needed (the
    corpus is natively 16 kHz — resampling is a no-op safety net), re-encodes
    as 16-bit PCM, and writes ``data/hf/aishell1/`` via
    :func:`prever_bias.data.download.records_to_arrow`. Wavs without a
    transcript line are skipped (counted in stats).

    Args:
        force: Re-convert even when ``conversion_stats.json`` exists.
        max_rows: Optional row cap (smoke runs).

    Returns:
        Stats dict, or None when skipped.
    """
    stats_path = ARROW_DIR / "conversion_stats.json"
    if stats_path.exists() and not force:
        log("convert: already converted (skip; --force to redo)")
        return json.loads(stats_path.read_text(encoding="utf-8"))

    from prever_bias.audio.resample import resample
    import soundfile as sf

    split_dirs = find_split_dirs()
    transcript = parse_transcript(find_transcript())
    records: list[dict] = []
    n_no_text = 0
    n_resampled = 0
    t0 = time.time()
    for split in ("train", "dev", "test"):
        for i, p in enumerate(list_wavs(split_dirs[split]), 1):
            if max_rows is not None and len(records) >= max_rows:
                break
            text = transcript.get(p.stem, "")
            if not text:
                n_no_text += 1
                continue
            x, sr = sf.read(str(p), dtype="float32", always_2d=False)
            x = np.asarray(x, dtype=np.float32).reshape(-1)
            if sr != SAMPLE_RATE:
                x = resample(x, sr, SAMPLE_RATE)
                n_resampled += 1
            records.append({
                "audio_id": f"aishell1:{p.stem}",
                "audio_bytes": wav_bytes_from_array(x, SAMPLE_RATE),
                "sampling_rate": SAMPLE_RATE,
                "text": text,
                "split": split,
                "speaker": p.parent.name,
                "duration_s": float(x.size) / SAMPLE_RATE,
                "extra": json.dumps({"src_path": str(p.relative_to(RAW_DIR))}, ensure_ascii=False),
            })
            if i % 20000 == 0:
                log(f"convert[{split}]: {i} wavs scanned, {len(records)} records")
    log(f"convert: {len(records)} records decoded in {time.time() - t0:.0f}s "
        f"(no-transcript skipped={n_no_text}, resampled={n_resampled})")
    stats = records_to_arrow(records, ARROW_DIR, sr=SAMPLE_RATE)
    stats.update({
        "dataset": "aishell1",
        "source": "openslr_tar",
        "official_url": "https://www.openslr.org/33/",
        "license": "Apache-2.0 (free for academic use)",
        "n_no_transcript_skipped": n_no_text,
        "n_resampled": n_resampled,
        "elapsed_s": round(time.time() - t0, 1),
        "converted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    ARROW_DIR.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"convert DONE rows={stats['n_rows']} hours={stats['hours']} -> {stats_path}")
    return stats


# --------------------------------------------------------------------------
# stage: segments
# --------------------------------------------------------------------------

def _save_npz(path: Path, waveforms: list[np.ndarray], items: list[dict]) -> None:
    """Save variable-length waveforms + meta as npz + json (EN layout mirror).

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


def stage_segments(force: bool = False) -> None:
    """Build AISHELL-1 background segment pools (EN ``stage_segments`` mirror).

    Targets mirror the English pools (train 3200 >= 4.3 s, dev 1500 >= 4.3 s,
    test 1200 <= 12 s; seed 12345). Output: ``experiments/data/segments/
    aishell_<split>.npz`` + ``.json`` — new names so the English
    ``segments/<split>.npz`` pools are untouched.

    Args:
        force: Rebuild even when the npz already exists.
    """
    import soundfile as sf

    split_dirs = find_split_dirs()
    rng = np.random.default_rng(12345)
    for split, target, min_dur, max_dur in (
        ("train", 3200, 4.3, None),
        ("dev", 1500, 4.3, None),
        ("test", 1200, 0.0, 12.0),
    ):
        out_path = SEGMENTS_DIR / f"aishell_{split}"
        if out_path.with_suffix(".npz").exists() and not force:
            log(f"segments[aishell_{split}]: exists, skip")
            continue
        wavs = list_wavs(split_dirs[split])
        # header-only duration pre-filter (fast), then seeded shuffle like EN
        cand: list[Path] = []
        for p in wavs:
            try:
                with wave.open(str(p), "rb") as w:
                    dur = w.getnframes() / w.getframerate()
            except Exception:  # noqa: BLE001
                continue
            if dur >= min_dur and (max_dur is None or dur <= max_dur):
                cand.append(p)
        rng.shuffle(cand)
        waveforms: list[np.ndarray] = []
        items: list[dict] = []
        for p in cand:
            if len(waveforms) >= target:
                break
            try:
                x, sr = sf.read(str(p), dtype="float32", always_2d=False)
            except Exception:  # noqa: BLE001
                continue
            x = np.asarray(x, dtype=np.float32).reshape(-1)
            if sr != SAMPLE_RATE:
                from prever_bias.audio.resample import resample
                x = resample(x, sr, SAMPLE_RATE)
            waveforms.append(x)
            items.append({
                "id": p.stem,
                "speaker": p.parent.name,
                "duration_s": round(x.size / SAMPLE_RATE, 3),
            })
        _save_npz(out_path, waveforms, items)
        log(f"segments[aishell_{split}]: kept {len(waveforms)}/{len(cand)} utterances")


# --------------------------------------------------------------------------

def main() -> int:
    """CLI entry point.

    Returns:
        Exit code 0.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["all", "verify", "convert", "segments"], default="all")
    ap.add_argument("--force", action="store_true", help="redo existing outputs")
    ap.add_argument("--max-rows", type=int, default=None, help="smoke-scale row cap")
    args = ap.parse_args()
    stages = ["verify", "convert", "segments"] if args.stage == "all" else [args.stage]
    for stage in stages:
        log(f"=== stage {stage} ===")
        if stage == "verify":
            stage_verify()
        elif stage == "convert":
            stage_convert(force=args.force, max_rows=args.max_rows)
        else:
            stage_segments(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())