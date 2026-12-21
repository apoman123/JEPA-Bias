"""Window masking, duration estimation, and per-utterance residual normalization.

Proposal §12.3: window length is estimated from phoneme count; residuals are
z-scored per utterance against K random control windows so scores are
comparable across utterances, vocabularies, and speakers (the "residual
scale drift" pitfall, §12.9).
"""

from __future__ import annotations

import numpy as np
import torch


def estimate_window_frames(
    phoneme_count: int,
    hop: int = 160,
    sample_rate: int = 16000,
    ms_per_phoneme: tuple[float, float] = (60.0, 80.0),
    jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Estimate a hotword window length in mel frames.

    Args:
        phoneme_count: Number of phonemes (Mandarin: syllable count works
            with ms_per_phoneme set to the syllable range, §12.3).
        hop: Mel hop size in samples.
        sample_rate: Sample rate in Hz.
        ms_per_phoneme: (min, max) milliseconds per phoneme.
        jitter: Relative jitter fraction, e.g. 0.3 = +/-30% (proposal §12.3).
        rng: Optional numpy Generator for jitter sampling.

    Returns:
        Window length in frames (>= 1).
    """
    if phoneme_count < 1:
        raise ValueError("phoneme_count must be >= 1")
    # per-phoneme ms scaled by the phoneme count (proposal §12.3: window
    # length = phoneme count x ms_per_phoneme); the multiplication was
    # missing before, giving every word a fixed ~60-80 ms window.
    if rng is not None:
        ms = float(rng.uniform(*ms_per_phoneme)) * phoneme_count
    else:
        ms = 0.5 * (ms_per_phoneme[0] + ms_per_phoneme[1]) * phoneme_count
    if jitter > 0:
        r = rng if rng is not None else np.random.default_rng()
        ms *= float(r.uniform(1.0 - jitter, 1.0 + jitter))
    frames = int(round(ms / 1000.0 * sample_rate / hop))
    return max(1, frames)


def sample_control_windows(
    n_frames: int,
    candidate_spans: list[tuple[int, int]],
    k: int = 8,
    win_len: int = 16,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, int]]:
    """Sample K random windows that do not overlap any candidate span.

    Args:
        n_frames: Total frame count of the utterance.
        candidate_spans: (start, end) frame spans to avoid.
        k: Number of control windows.
        win_len: Control window length in frames.
        rng: Optional numpy Generator.

    Returns:
        List of (start, end) spans; may be shorter than k if the utterance
        is too short to place non-overlapping windows.
    """
    r = rng if rng is not None else np.random.default_rng()
    if n_frames <= win_len:
        return []

    def overlaps(s: int, e: int) -> bool:
        return any(not (e <= cs or s >= ce) for cs, ce in candidate_spans)

    controls: list[tuple[int, int]] = []
    max_attempts = 50 * k
    for _ in range(max_attempts):
        if len(controls) >= k:
            break
        s = int(r.integers(0, n_frames - win_len + 1))
        e = s + win_len
        if not overlaps(s, e):
            controls.append((s, e))
    return controls


def apply_window_mask(mel: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
    """Zero out mel frames inside the given spans (per batch item, span list).

    Args:
        mel: (B, n_mels, T) log-mel.
        spans: Per-batch-item list of (start, end) frame spans (same length
            as B). Spans are clamped to the mel range.

    Returns:
        Masked copy of mel; input is not modified.
    """
    if len(spans) != mel.shape[0]:
        raise ValueError(f"spans length {len(spans)} != batch size {mel.shape[0]}")
    out = mel.clone()
    t = mel.shape[2]
    for b, span_list in enumerate(spans):
        for s, e in span_list:
            s = max(0, min(s, t))
            e = max(s, min(e, t))
            if e > s:
                out[b, :, s:e] = 0.0
    return out


def window_key_mask(n_frames: int, spans: list[tuple[int, int]]) -> torch.Tensor:
    """Build an attention key-padding mask over window spans.

    Args:
        n_frames: Total frame count.
        spans: List of (start, end) frame spans to mask out.

    Returns:
        Bool tensor (n_frames,), True = frame belongs to a masked window
        (to be ignored by attention).
    """
    mask = torch.zeros(n_frames, dtype=torch.bool)
    for s, e in spans:
        s = max(0, s)
        e = min(n_frames, e)
        if e > s:
            mask[s:e] = True
    return mask


def window_offsets(win_len: int) -> torch.Tensor:
    """Relative position offsets for a window.

    Args:
        win_len: Window length in frames.

    Returns:
        Long tensor [0, 1, ..., win_len-1].
    """
    return torch.arange(win_len, dtype=torch.long)


def residual_normalize(
    r_cand: torch.Tensor,
    r_controls: torch.Tensor,
    std_floor: float = 1e-3,
    eps: float = 1e-6,
    z_clip: float = 3.0,
) -> torch.Tensor:
    """Per-utterance z-score of a candidate residual against control windows.

    Args:
        r_cand: (B,) candidate residual.
        r_controls: (B, K) control-window residuals (same hotword conditioning).
        std_floor: If the control std is below this, fall back to centering
            only (avoids amplifying noise on degenerate utterances).
        eps: Numerical epsilon.
        z_clip: Robust-z clip. Utterances whose control std sits just above
            the floor would otherwise produce |z| in the hundreds and drown
            the batch statistics (observed on real insertions: present-class
            score std 1.5 vs absent 0.7). ``None``/``<=0`` disables.

    Returns:
        (B,) normalized residual.
    """
    if r_controls.dim() != 2:
        raise ValueError(f"expected (B, K) controls, got {tuple(r_controls.shape)}")
    # numpy-style median: average of the two middle order statistics for
    # even K (torch.median returns the lower middle -- biased at K=8).
    sorted_c, _ = torch.sort(r_controls, dim=1)
    k = r_controls.shape[1]
    mid = k // 2
    if k % 2 == 1:
        med = sorted_c[:, mid]
    else:
        med = 0.5 * (sorted_c[:, mid - 1] + sorted_c[:, mid])
    std = r_controls.std(dim=1, unbiased=False)
    centered = r_cand - med
    low_std = std < std_floor
    out = torch.where(low_std, centered, centered / (std + eps))
    if z_clip is not None and z_clip > 0:
        out = torch.clamp(out, -float(z_clip), float(z_clip))
    return out