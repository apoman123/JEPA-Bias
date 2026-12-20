"""Energy-based VAD segmentation for corpus prep (proposal §12.1 step 1)."""

from __future__ import annotations

import numpy as np


def frame_energy(
    waveform: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Compute per-frame RMS energy.

    Args:
        waveform: 1-D float array.
        sample_rate: Sample rate in Hz.
        frame_ms: Frame length in ms.
        hop_ms: Hop length in ms.

    Returns:
        1-D array of per-frame RMS energy.
    """
    frame = max(1, int(sample_rate * frame_ms / 1000))
    hop = max(1, int(sample_rate * hop_ms / 1000))
    if len(waveform) < frame:
        return np.array([float(np.sqrt(np.mean(waveform ** 2)))]) if len(waveform) else np.zeros(1)
    n_frames = 1 + (len(waveform) - frame) // hop
    energy = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = waveform[i * hop : i * hop + frame]
        energy[i] = np.sqrt(np.mean(seg.astype(np.float64) ** 2))
    return energy


def speech_mask(energy: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Threshold frame energy into a speech/silence mask.

    Args:
        energy: Per-frame RMS energy (see :func:`frame_energy`).
        threshold: Explicit threshold; default = mean + 0.5 * std of energy.

    Returns:
        Boolean array, True where speech.
    """
    if threshold is None:
        threshold = float(np.mean(energy) + 0.5 * np.std(energy))
    return energy >= threshold


def segment(
    waveform: np.ndarray,
    sample_rate: int,
    min_s: float = 5.0,
    max_s: float = 30.0,
    max_gap_s: float = 0.3,
    threshold: float | None = None,
) -> list[tuple[float, float]]:
    """Segment a waveform into speech intervals via energy VAD.

    Merges gaps shorter than ``max_gap_s``, drops segments shorter than
    ``min_s``, and splits segments longer than ``max_s``.

    Args:
        waveform: 1-D float array.
        sample_rate: Sample rate in Hz.
        min_s: Minimum kept segment length in seconds.
        max_s: Maximum segment length in seconds (longer ones are split).
        max_gap_s: Gaps up to this length are merged into surrounding speech.
        threshold: Explicit VAD energy threshold (see :func:`speech_mask`).

    Returns:
        List of (start_s, end_s) tuples in waveform time.
    """
    hop_ms = 10.0
    energy = frame_energy(waveform, sample_rate, hop_ms=hop_ms)
    mask = speech_mask(energy, threshold)
    hop_s = hop_ms / 1000.0

    # collect raw speech runs
    runs: list[list[int]] = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(mask)])
    if not runs:
        return []

    # merge short gaps
    merged = [runs[0]]
    for run in runs[1:]:
        if (run[0] - merged[-1][1]) * hop_s <= max_gap_s:
            merged[-1][1] = run[1]
        else:
            merged.append(run)

    # convert to seconds, drop short, split long
    segments: list[tuple[float, float]] = []
    for s, e in merged:
        t0, t1 = s * hop_s, e * hop_s
        if t1 - t0 < min_s:
            continue
        n_split = int(np.ceil((t1 - t0) / max_s))
        step = (t1 - t0) / n_split
        for k in range(n_split):
            segments.append((t0 + k * step, t0 + (k + 1) * step))
    return segments