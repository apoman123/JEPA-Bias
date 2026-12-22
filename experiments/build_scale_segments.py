"""Build FULL-rare5k background segments (~105-116h) for Mode B scale-up.

Improvement 6 Stage B: unlike ``build_experiment_data.stage_segments`` (capped
at 3200/1500/1200 utterances for the ~9.75h baseline), this keeps EVERY rare5k
utterance so the pretrain encoder sees the full corpus. Writes to a separate
``segments_116h/`` dir so the baseline segments stay intact for the learning
curve (9.75h -> 116h -> 960h).

Usage:
    python experiments/build_scale_segments.py            # Stage B (~116h, rare5k)
    python experiments/build_scale_segments.py --full    # Stage C (~960h, +train.360/500)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from common import DATA_DIR, SAMPLE_RATE, log  # noqa: E402
from build_experiment_data import (  # noqa: E402
    RAW_DIR,
    _decode_row_audio,
    _shard_paths,
)

# Duration rules mirror stage_segments: train/dev need >= 4.3s (4s crops);
# test keeps <= 12s utterances. No count cap (that is the whole point).
RULES: tuple[tuple[str, float, float | None], ...] = (
    ("train", 4.3, None),
    ("dev", 4.3, None),
    ("test", 0.0, 12.0),
)
# --full (Stage C, ~960h) train pool: the three LibriSpeech train splits.
FULL_TRAIN_SUBDIRS = ("clean/train.100", "clean/train.360", "other/train.500")


def _shards_for(split: str, full: bool) -> list[Path]:
    """Parquet shard paths for a split; ``--full`` widens train to ~960h.

    Args:
        split: Split name (train/dev/test).
        full: When True, the train split pools train.100 + train.360 +
            train.500 (~960h); other splits are unchanged.

    Returns:
        Sorted list of parquet paths.
    """
    if full and split == "train":
        shards: list[Path] = []
        for sub in FULL_TRAIN_SUBDIRS:
            shards.extend(sorted((RAW_DIR / sub).glob("*.parquet")))
        return shards
    return _shard_paths(split)


def _save_npz_fast(path: Path, waveforms: list[np.ndarray], items: list[dict]) -> None:
    """Save waveforms + meta as UNCOMPRESSED npz + json (fast; disk is ample).

    Mirrors ``build_experiment_data._save_npz`` layout (flat waveforms +
    offsets in the npz, items in a sibling json) but skips zlib compression,
    which is the write bottleneck for ~100h segment pools and prohibitive at
    960h scale. ``load_chunk_mels`` reads either format via ``np.load``.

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
    np.savez(path.with_suffix(".npz"), waveforms=flat,
             offsets=np.asarray(offsets, dtype=np.int64))
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)


def build_split(shards: list[Path], out_path: Path, tag: str,
                min_dur: float, max_dur: float | None) -> None:
    """Decode and cache every utterance across ``shards`` (no count cap).

    Args:
        shards: Parquet shard paths to read (from :func:`_shards_for`).
        out_path: Base output path (``.npz``/``.json`` siblings written).
        tag: Log label (``segments_116h`` / ``segments_960h``).
        min_dur: Minimum utterance duration in seconds.
        max_dur: Maximum utterance duration in seconds (None = no upper cap).
    """
    if out_path.with_suffix(".npz").exists():
        log(f"{tag}[{out_path.stem}]: exists, skip")
        return
    cand: list[dict] = []
    for shard in shards:
        table = pq.read_table(str(shard), columns=["id", "text", "audio"])
        cand.extend(table.to_pylist())
    waveforms: list = []
    items: list[dict] = []
    hours = 0.0
    for row in cand:
        try:
            x = _decode_row_audio(row)
        except Exception:  # noqa: BLE001 - skip undecodable rows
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
        hours += dur
    # Free the raw parquet rows (compressed audio + metadata, tens of GB) before
    # saving: _save_npz_fast concatenates the decoded waveforms into one flat
    # array (~2x waveform size at peak), and keeping `cand` resident on top can
    # OOM a 499GB host at 960h. Capture the count the log needs first.
    n_cand = len(cand)
    del cand
    _save_npz_fast(out_path, waveforms, items)
    log(f"{tag}[{out_path.stem}]: kept {len(waveforms)}/{n_cand} "
        f"utterances (~{hours / 3600:.1f}h)")


def main() -> int:
    """CLI entry: build scale-up segments (Stage B ~116h, or --full ~960h).

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Stage C ~960h: pool train.100+train.360+train.500 "
                             "into segments_960h (default: Stage B rare5k ~116h)")
    args = parser.parse_args()
    out_dir = DATA_DIR / ("segments_960h" if args.full else "segments_116h")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, lo, hi in RULES:
        build_split(_shards_for(split, args.full), out_dir / split, out_dir.name, lo, hi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())