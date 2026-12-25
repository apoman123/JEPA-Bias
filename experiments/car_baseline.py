"""CAR-style heuristic gate (AFG-Bias-inspired): simplified cosine template gating.

DISPLAY NAME (baseline audit §5 P0 relabel, WS-C C1.1): in report tables and
paper text these arms are "CAR-style heuristic gate (AFG-Bias-inspired)" --
internal KEYS ``car_word_gate`` / ``car_utt_gate`` are frozen. No claim may
cast these arms AS AFG-Bias or claim "beats AFG-Bias": the faithful AFG-Bias
reproduction is WS-A (still running), and comparison-eligibility language
must not pre-empt it.

Honest status (proposal §6.6.2 Tier-2 discipline): this is NOT the AFG-Bias
model — its trained cross-modal retrieval space is not public. It is a
clearly-labeled **simplified reimplementation** of the CAR *idea*: a
hand-crafted acoustic-evidence similarity (sliding windows + max-style
aggregation) with a hand-tuned decision, gated here through the SAME
calibration protocol (target FPR) as JEPA-Bias so the learned-vs-
heuristic contrast is measured under one harness.

Similarity: each hotword gets a mel template from its TTS renderings
(mean-pooled log-mel over voices, L2-normalized); an utterance window gets
the same treatment; score = max over windows of the cosine (with a
top-3 mean for stability — the max-mean aggregation spirit of CAR).

Superseded (2026-12-24): the faithful AFG-Bias mechanism adaptation for
Whisper-large-v3 (learned cross-modal projector space + paper-faithful CAR
Eq. 1-2 + HotwordBiasModule + sparse-masked learned-bias logits fusion)
lives in ``experiments/afgbias_whisper.py`` / ``run_afgbias_baseline.py``
(arm ``afgbias_whisper``); see docs/AFG_BIAS_WHISPER_ADAPTATION.md. This
strawman is retained only for the historical v2/v2zh result files.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR

from jepa_bias.audio.frontend import LogMelFrontend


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


# ---------------------------------------------------------------------------
# Frame-level (sequence) CAR -- the mean-pooled version above collapses the
# window to one spectral vector and destroys the temporal/phonetic structure
# that distinguishes a hotword from random speech (observed: it scored
# ABSENT windows ABOVE present ones, AUC 0.34). The sequence version keeps
# the mel sequence and scores with a coverage similarity (each template frame
# finds its best-matching window frame), preserving phonetic order.
# ---------------------------------------------------------------------------


def _resample_mel(mel: np.ndarray, target_len: int) -> np.ndarray:
    """Nearest-neighbour resample a (n_mels, T) mel sequence to target_len.

    Args:
        mel: (n_mels, T) log-mel sequence.
        target_len: desired frame count.

    Returns:
        (n_mels, target_len) resampled sequence.
    """
    T = mel.shape[1]
    if T == target_len:
        return mel
    idx = np.clip((np.arange(target_len) * T) // max(1, target_len), 0, T - 1)
    return mel[:, idx]


def build_templates_seq(
    words: list[str],
    voices: list[str],
    frontend: LogMelFrontend,
    cache_path: Path | None = None,
    target_len: int = 40,
    cache_root: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Build per-word mel SEQUENCE templates (n_mels, target_len) from cached TTS.

    Voices are resampled to a common length then averaged, so the template
    captures the word's phonetic trajectory rather than a single voice's
    timing.

    Args:
        words: Hotword words.
        voices: piper voices whose cached renderings are averaged.
        frontend: Log-mel frontend.
        cache_path: Optional npz destination (reused when present).
        target_len: common template length in frames.
        cache_root: TTS cache root override (WS3 zh: ``tts_cache_zh``);
            None = the historical EN ``piper_cache``.
        models_dir: Piper model dir override; None = ``piper_models``.

    Returns:
        Word -> (n_mels, target_len) float32 mel sequence.
    """
    from tts_backend import make_backend

    if cache_path is not None and Path(cache_path).exists():
        blob = np.load(cache_path, allow_pickle=True)
        return {str(w): blob[f"seq_{i}"] for i, w in enumerate(blob["words"])}
    tts_cache = cache_root if cache_root is not None else DATA_DIR / "piper_cache"
    piper_models = models_dir if models_dir is not None else DATA_DIR / "piper_models"
    templates: dict[str, np.ndarray] = {}
    for w in words:
        seqs = []
        for voice in voices:
            backend = make_backend(voice, tts_cache, piper_models)
            if backend.has(w) or voice.startswith("piper:"):
                wav = backend.synthesize(w)
                mel = frontend(torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)).numpy()[0]
                seqs.append(mel)
        if not seqs:
            continue
        templates[w] = np.mean(np.stack([_resample_mel(s, target_len) for s in seqs]), axis=0).astype(np.float32)
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            words=np.asarray(list(templates.keys())),
            **{f"seq_{i}": v for i, (_, v) in enumerate(templates.items())},
        )
    common.log(f"car seq templates: {len(templates)}/{len(words)} words (len={target_len})")
    return templates


def window_mel_seq(frontend: LogMelFrontend, waveform: np.ndarray, span: tuple[int, int]) -> np.ndarray:
    """Extract the (n_mels, T_win) log-mel sequence for one frame span.

    Args:
        frontend: Log-mel frontend.
        waveform: 1-D audio.
        span: (start_frame, end_frame) at frontend hop resolution.

    Returns:
        (n_mels, T_win) float32 log-mel sequence.
    """
    mel = frontend(torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0)).numpy()[0]
    s, e = span
    return mel[:, s:e]


def car_score_coverage(window_mel: np.ndarray, template_mel: np.ndarray, center: bool = False) -> float:
    """Frame-level coverage similarity between a window and a word template.

    For each template frame, take the max cosine against any window frame,
    then average over template frames ("does the window contain the word's
    phonetic trajectory?"). Unlike mean-pool cosine this keeps temporal order.

    Args:
        window_mel: (n_mels, T_win) window log-mel.
        template_mel: (n_mels, T_tpl) word template log-mel.
        center: subtract the per-frame mean across mel bins first (removes the
            overall-energy DC component that inflates all cosines).

    Returns:
        Scalar similarity in [-1, 1] (0.0 when empty).
    """
    w, t = window_mel, template_mel
    if w.shape[1] == 0 or t.shape[1] == 0:
        return 0.0
    if center:
        w = w - w.mean(axis=0, keepdims=True)
        t = t - t.mean(axis=0, keepdims=True)
    w = w / (np.linalg.norm(w, axis=0, keepdims=True) + 1e-8)
    t = t / (np.linalg.norm(t, axis=0, keepdims=True) + 1e-8)
    cos = t.T @ w  # (T_tpl, T_win)
    return float(cos.max(axis=1).mean())