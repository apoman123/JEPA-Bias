"""Dependency-free resampling and speed perturbation (linear interpolation)."""

from __future__ import annotations

import numpy as np


def resample(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1-D waveform by linear interpolation.

    Args:
        waveform: 1-D float array.
        orig_sr: Original sample rate.
        target_sr: Target sample rate.

    Returns:
        Resampled 1-D float32 array (same dtype as input family).
    """
    if orig_sr == target_sr:
        return waveform.astype(np.float32, copy=False)
    n_orig = len(waveform)
    n_target = int(round(n_orig * target_sr / orig_sr))
    if n_target < 2 or n_orig < 2:
        return waveform.astype(np.float32)
    x_old = np.arange(n_orig, dtype=np.float64)
    x_new = np.linspace(0.0, n_orig - 1.0, n_target)
    return np.interp(x_new, x_old, waveform).astype(np.float32)


def speed_perturb(waveform: np.ndarray, factor: float) -> np.ndarray:
    """Time-stretch a waveform by a factor (>1 = faster/shorter).

    Pure resampling-based perturbation (pitch shifts with speed); adequate
    for insertion-pipeline training data per proposal §12.1 step 3.

    Args:
        waveform: 1-D float array.
        factor: Speed factor, e.g. 1.1 makes audio 10% faster/shorter.

    Returns:
        Time-stretched 1-D float32 array.
    """
    if abs(factor - 1.0) < 1e-6 or len(waveform) < 2:
        return waveform.astype(np.float32, copy=False)
    n_out = max(1, int(round(len(waveform) / factor)))
    x_old = np.arange(len(waveform), dtype=np.float64)
    x_new = np.linspace(0.0, len(waveform) - 1.0, n_out)
    return np.interp(x_new, x_old, waveform).astype(np.float32)