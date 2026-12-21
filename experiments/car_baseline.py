"""AFG-Bias-style CAR baseline: simplified cosine template gating.

Honest status (proposal §6.6.2 Tier-2 discipline): this is NOT the AFG-Bias
model — its trained cross-modal retrieval space is not public. It is a
clearly-labeled **simplified reimplementation** of the CAR *idea*: a
hand-crafted acoustic-evidence similarity (sliding windows + max-style
aggregation) with a hand-tuned decision, gated here through the SAME
calibration protocol (target FPR) as PreVer-Bias so the learned-vs-
heuristic contrast is measured under one harness.

Similarity: each hotword gets a mel template from its TTS renderings
(mean-pooled log-mel over voices, L2-normalized); an utterance window gets
the same treatment; score = max over windows of the cosine (with a
top-3 mean for stability — the max-mean aggregation spirit of CAR).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR

from prever_bias.audio.frontend import LogMelFrontend


def _mel_meanpool(frontend: LogMelFrontend, waveform: np.ndarray) -> np.ndarray:
    """Mean-pooled L2-normalized log-mel of one waveform.

    Args:
        frontend: Log-mel frontend.
        waveform: 1-D float32 audio.

    Returns:
        (n_mels,) float32 vector, L2-normalized.
    """
    mel = frontend(torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0))
    vec = mel.numpy().mean(axis=-1).reshape(-1)  # (1, M, T) -> (M,)
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)


def build_templates(
    words: list[str],
    voices: list[str],
    frontend: LogMelFrontend,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Build per-word mel templates from cached TTS renderings.

    Args:
        words: Hotword words.
        voices: edge-tts voices whose cached renderings are averaged.
        frontend: Log-mel frontend.
        cache_path: Optional npz destination (reused when present).

    Returns:
        Word -> (n_mels,) L2-normalized template vector.
    """
    from tts_backend import make_backend

    if cache_path is not None and Path(cache_path).exists():
        blob = np.load(cache_path, allow_pickle=True)
        return {str(w): blob[f"tpl_{i}"] for i, w in enumerate(blob["words"])}

    templates: dict[str, np.ndarray] = {}
    for w in words:
        vecs = []
        for voice in voices:
            backend = make_backend(
                voice, DATA_DIR / "piper_cache", DATA_DIR / "piper_models"
            )
            if backend.has(w) or voice.startswith("piper:"):
                vecs.append(_mel_meanpool(frontend, backend.synthesize(w)))
        if not vecs:
            continue
        tmpl = np.mean(np.stack(vecs), axis=0)
        norm = float(np.linalg.norm(tmpl))
        templates[w] = (tmpl / norm).astype(np.float32) if norm > 0 else tmpl.astype(np.float32)
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            words=np.asarray(list(templates.keys())),
            **{f"tpl_{i}": v for i, (_, v) in enumerate(templates.items())},
        )
    common.log(f"car templates: {len(templates)}/{len(words)} words")
    return templates


def _window_vectors(frontend: LogMelFrontend, waveform: np.ndarray, spans: list[tuple[int, int]], hop: int = 160) -> np.ndarray:
    """Mean-pooled L2 window vectors for frame spans of one waveform.

    Args:
        frontend: Log-mel frontend.
        waveform: 1-D float32 audio.
        spans: (start_frame, end_frame) tuples at ``hop`` resolution.
        hop: Frontend hop in samples.

    Returns:
        (n_spans, n_mels) float32 array, rows L2-normalized.
    """
    mel = frontend(torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0)).numpy()[0]
    out = []
    for s, e in spans:
        seg = mel[:, s:e]
        vec = seg.mean(axis=-1)
        norm = float(np.linalg.norm(vec))
        out.append(vec / norm if norm > 0 else vec)
    return np.stack(out).astype(np.float32) if out else np.zeros((0, mel.shape[0]), np.float32)


def car_score_word(
    window_vecs: np.ndarray,
    template: np.ndarray,
    top_k: int = 3,
) -> float:
    """CAR-style score for one word against precomputed window vectors.

    score = mean of the top-``top_k`` window cosines (max-mean aggregation
    spirit: the best-matching windows carry the evidence).

    Args:
        window_vecs: (n_windows, M) L2-normalized window vectors.
        template: (M,) L2-normalized word template.
        top_k: Number of best windows averaged.

    Returns:
        Scalar score in [-1, 1] (0.0 when no windows).
    """
    if window_vecs.shape[0] == 0:
        return 0.0
    cos = window_vecs @ template
    top = np.sort(cos)[-min(top_k, len(cos)) :]
    return float(top.mean())


def car_sliding_spans(n_frames: int, win_len: int, stride_frac: float = 0.5) -> list[tuple[int, int]]:
    """Tile an utterance with candidate windows.

    Args:
        n_frames: Total mel frames.
        win_len: Window length in frames.
        stride_frac: Stride as a fraction of window length.

    Returns:
        List of (start, end) frame spans.
    """
    win_len = max(2, min(win_len, n_frames))
    stride = max(1, int(win_len * stride_frac))
    return [(s, min(s + win_len, n_frames)) for s in range(0, max(1, n_frames - win_len + 1), stride)]