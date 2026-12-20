"""Deterministic synthetic corpus helpers for offline tests and smoke runs.

Generates noise+tone background utterances with stable seeds so unit,
integration, and system tests never need real audio downloads.
"""

from __future__ import annotations

import numpy as np


def make_synthetic_background(
    seconds: float,
    sample_rate: int = 16000,
    seed: int = 0,
    amplitude: float = 0.4,
) -> np.ndarray:
    """Generate a deterministic noise+tone background utterance.

    Args:
        seconds: Utterance duration in seconds.
        sample_rate: Sample rate in Hz.
        seed: RNG seed (same seed -> identical waveform).
        amplitude: Peak amplitude cap of the output.

    Returns:
        1-D float32 waveform.
    """
    rng = np.random.default_rng(seed)
    n = max(1, int(seconds * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    noise = rng.normal(size=n)
    tone = np.sin(2.0 * np.pi * 110.0 * t) * (1.0 + 0.5 * np.sin(2.0 * np.pi * 0.7 * t))
    audio = 0.06 * noise.astype(np.float64) + 0.05 * tone
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * amplitude
    return audio.astype(np.float32)


def make_speech_like_bursts(
    seconds: float,
    sample_rate: int = 16000,
    burst_spec: list[tuple[float, float]] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Generate near-silence background with loud tone bursts (VAD testing).

    Args:
        seconds: Total duration in seconds.
        sample_rate: Sample rate in Hz.
        burst_spec: List of (start_s, end_s) burst ranges; default one burst
            in the middle third.
        seed: Unused (deterministic output); kept for API symmetry.

    Returns:
        1-D float32 waveform (quiet background ~0.005 amplitude).
    """
    del seed
    n = max(1, int(seconds * sample_rate))
    audio = 0.005 * np.random.default_rng(123).normal(size=n)
    if burst_spec is None:
        burst_spec = [(seconds / 3.0, 2.0 * seconds / 3.0)]
    for start_s, end_s in burst_spec:
        s = max(0, int(start_s * sample_rate))
        e = min(n, int(end_s * sample_rate))
        if e <= s:
            continue
        t = np.arange(e - s, dtype=np.float64) / sample_rate
        audio[s:e] += 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)