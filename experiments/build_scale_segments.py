"""Build FULL-rare5k background segments (~105-116h) for Mode B scale-up.

Improvement 6 Stage B: unlike ``build_experiment_data.stage_segments`` (capped
at 3200/1500/1200 utterances for the ~9.75h baseline), this keeps EVERY rare5k
utterance so the pretrain encoder sees the full corpus. Writes to a separate
``segments_116h/`` dir so the baseline segments stay intact for the learning
curve (9.75h -> 116h -> 960h).

Usage:
    python experiments/build_scale_segments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from common import DATA_DIR, SAMPLE_RATE, log  # noqa: E402
from build_experiment_data import (  # noqa: E402
    _decode_row_audio,
    _shard_paths,
)

OUT_DIR = DATA_DIR / "segments_116h"
# Duration rules mirror stage_segments: train/dev need >= 4.3s (4s crops);
# test keeps <= 12s utterances. No count cap (that is the whole point).
RULES: tuple[tuple[str, float, float | None], ...] = (
    ("train", 4.3, None),
    ("dev", 4.3, None),
    ("test", 0.0, 12.0),
)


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


def build_split(split: str, min_dur: float, max_dur: float | None) -> None:
    """Decode and cache every rare5k utterance of ``split`` (no count cap).

    Args:
        split: Split name (maps to rare5k parquet shards via ``_shard_paths``).
        min_dur: Minimum utterance duration in seconds.
        max_dur: Maximum utterance duration in seconds (None = no upper cap).
    """
    out_path = OUT_DIR / split
    if out_path.with_suffix(".npz").exists():
        log(f"segments_116h[{split}]: exists, skip")
        return
    cand: list[dict] = []
    for shard in _shard_paths(split):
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
    _save_npz_fast(out_path, waveforms, items)
    log(f"segments_116h[{split}]: kept {len(waveforms)}/{len(cand)} "
        f"utterances (~{hours / 3600:.1f}h)")


def main() -> int:
    """CLI entry: build full-rare5k segments for all splits.

    Returns:
        Exit code (0 ok).
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, lo, hi in RULES:
        build_split(split, lo, hi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())