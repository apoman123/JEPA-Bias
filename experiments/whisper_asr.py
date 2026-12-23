"""Frozen Whisper adapter: transcription + sparse-mask logits fusion.

Implements the proposal §4.3(a) integration path on a real frozen base
model: verified hotwords add ``alpha_gate`` to their subword token logits
at every decoding step via a custom :class:`transformers.LogitsProcessor`;
a sparse bias matrix keeps every non-verified token untouched, so the
zero-harm / no-hallucination-spread guarantee of §4.3 holds structurally.

The base model is loaded frozen (eval + requires_grad False) and never
modified — the plug-and-play frozen-M path validated by AFG-Bias.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize_words(text: str) -> list[str]:
    """Normalize a transcript to comparable word tokens (lowercase alnum).

    Args:
        text: Raw transcript text.

    Returns:
        List of word tokens (apostrophes kept inside tokens).
    """
    return _WORD_RE.findall(text.lower())


class HotwordBiasProcessor:
    """Logits processor adding a per-item sparse hotword bias.

    Compatible with greedy and beam search: bias rows are replicated
    batch-major when ``scores`` has ``batch * num_beams`` rows.
    """

    def __init__(self, bias_matrix: torch.Tensor) -> None:
        """Store the (B, V) bias matrix.

        Args:
            bias_matrix: Per-item dense bias rows (mostly zeros; only
                verified hotword token ids carry ``alpha_gate``).
        """
        self.bias_matrix = bias_matrix

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Add the bias to decoded-step logits.

        Args:
            input_ids: Generated token ids so far (unused).
            scores: (B', V) raw logits from the frozen model.

        Returns:
            Bias-added logits (same dtype/shape as input).
        """
        del input_ids
        bias = self.bias_matrix
        dtype = scores.dtype
        bias = bias.to(scores.device, dtype=torch.float32)
        scores = scores.float()
        if scores.shape[0] == bias.shape[0]:
            return (scores + bias).to(dtype)
        if scores.shape[0] == bias.shape[0] * 4 or scores.shape[0] % bias.shape[0] == 0:
            factor = scores.shape[0] // bias.shape[0]
            return (scores + bias.repeat_interleave(factor, dim=0)).to(dtype)
        raise ValueError(f"bias/scores batch mismatch: {bias.shape[0]} vs {scores.shape[0]}")


class WhisperASR:
    """Frozen Whisper base model with verified-hotword logits fusion.

    Attributes:
        device: Torch device string.
        model_dir: Local snapshot directory of the pretrained model.
    """

    def __init__(self, model_dir: str | Path, device: str = "cuda", dtype=torch.float16) -> None:
        """Load processor + model frozen onto the device.

        Args:
            model_dir: Local model directory (no download at runtime).
            device: Target device.
            dtype: Generation dtype (fp16 on CUDA).
        """
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.model_dir = str(model_dir)
        self.device = device
        self.processor = WhisperProcessor.from_pretrained(self.model_dir)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_dir, torch_dtype=dtype
        )
        self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._token_cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------
    def words_to_token_ids(self, words: list[str], bare_only: bool = False) -> dict[str, list[int]]:
        """Map hotword words to their subword token id sequences.

        Both the bare and space-prefixed encodings are unioned (Whisper's
        BPE distinguishes ``cloud`` from ``" cloud"``; mid-sentence
        occurrences carry the leading space). Cached per word.

        ``bare_only`` skips the space-prefixed union: CJK content tokens
        are identical in both encodings (verified on AISHELL hotwords),
        and the prefixed variant only contributes the space token id --
        WS3 zh fusion uses bare-only to avoid biasing whitespace.

        Args:
            words: Hotword words.
            bare_only: Encode without the space-prefixed variant (zh).

        Returns:
            Word -> list of token ids (empty list when unencodable).
        """
        tok = self.processor.tokenizer
        for w in words:
            key = (w, True) if bare_only else w
            if key in self._token_cache:
                continue
            ids_a = tok(w, add_special_tokens=False)["input_ids"]
            if bare_only:
                self._token_cache[key] = ids_a
                continue
            ids_b = tok(" " + w, add_special_tokens=False)["input_ids"]
            self._token_cache[key] = sorted(set(ids_a) | set(ids_b))
        return {w: self._token_cache[(w, True) if bare_only else w] for w in words}

    def build_bias_matrix(
        self,
        bias_words_per_item: list[list[str]],
        alpha_gate: float,
        vocab_size: int | None = None,
        word_weights_per_item: list[dict[str, float]] | None = None,
        bare_only: bool = False,
    ) -> torch.Tensor:
        """Build the per-item sparse bias matrix (proposal §4.3a).

        Args:
            bias_words_per_item: Per-utterance list of verified words.
            alpha_gate: Bias magnitude for verified tokens.
            vocab_size: Override vocabulary size (default: tokenizer).
            word_weights_per_item: Optional per-item word -> relative
                weight in [0, 1] (WS2 lm_shallow_fusion arm). When given,
                each word's tokens carry ``alpha_gate * weight(word)``
                instead of the uniform ``alpha_gate``; a token shared by
                several words keeps the maximum weighted value. ``None``
                (default) preserves the uniform-magnitude behavior.
            bare_only: zh fusion -- encode hotwords without the space-
                prefixed BPE variant (default False = EN behavior).

        Returns:
            Float tensor (B, V); verified token ids carry the bias.
        """
        vocab_size = vocab_size or self.model.config.vocab_size
        id_map = self.words_to_token_ids(
            sorted({w for ws in bias_words_per_item for w in ws}), bare_only=bare_only
        )
        bias = torch.zeros(len(bias_words_per_item), vocab_size, dtype=torch.float32)
        for i, ws in enumerate(bias_words_per_item):
            weights = word_weights_per_item[i] if word_weights_per_item else None
            if weights is None:
                ids = sorted({t for w in ws for t in id_map.get(w, [])})
                if ids:
                    idx = torch.tensor(ids, dtype=torch.long)
                    idx = idx[idx < vocab_size]
                    bias[i, idx] = float(alpha_gate)
            else:
                for w in ws:
                    mag = float(alpha_gate) * float(weights.get(w, 1.0))
                    for t in id_map.get(w, []):
                        if t < vocab_size and mag > bias[i, t]:
                            bias[i, t] = mag
        return bias

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def transcribe(
        self,
        waveforms: list[np.ndarray],
        bias_words_per_item: list[list[str]] | None = None,
        alpha_gate: float = 0.0,
        batch_size: int = 8,
        max_new_tokens: int = 128,
        num_beams: int = 1,
        language: str = "en",
        word_weights_per_item: list[dict[str, float]] | None = None,
        tokenize_fn=None,
        bare_only: bool = False,
    ) -> tuple[list[list[str]], float]:
        """Transcribe a batch of waveforms, optionally with hotword fusion.

        Args:
            waveforms: 1-D float32 arrays at 16 kHz.
            bias_words_per_item: Per-utterance verified word lists (None or
                empty lists = no bias for that item).
            alpha_gate: Fusion bias magnitude (ignored without bias words).
            batch_size: Decoding batch size.
            max_new_tokens: Cap on generated tokens.
            num_beams: 1 = greedy; >1 = beam search (bias rows replicate).
            language: Decoding language hint.
            word_weights_per_item: Optional per-item word -> relative weight
                (WS2 lm_shallow_fusion); None = uniform magnitude.
            tokenize_fn: Hypothesis tokenizer (default ``tokenize_words``;
                WS3 zh passes ``zh_lang.tokenize_zh`` -- the EN regex
                yields empty lists for CJK text).
            bare_only: zh fusion encoding (see :meth:`build_bias_matrix`).

        Returns:
            Tuple (hypothesis word lists, total wall seconds).
        """
        import time

        if tokenize_fn is None:
            tokenize_fn = tokenize_words
        t0 = time.time()
        hyps: list[list[str]] = []
        for b in range(0, len(waveforms), batch_size):
            chunk = waveforms[b : b + batch_size]
            batch_bias = (
                bias_words_per_item[b : b + len(chunk)] if bias_words_per_item else None
            )
            batch_weights = (
                word_weights_per_item[b : b + len(chunk)]
                if word_weights_per_item else None
            )
            try:
                inputs = self.processor(
                    audio=[np.asarray(w, dtype=np.float32) for w in chunk],
                    sampling_rate=16000,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
            except (TypeError, ValueError):
                # older transformers: feature-extractor-style kwarg
                inputs = self.processor(
                    raw_speech=[np.asarray(w, dtype=np.float32) for w in chunk],
                    sampling_rate=16000,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
            # fp16 model: cast mel features to the model dtype
            if "input_features" in inputs:
                inputs["input_features"] = inputs["input_features"].to(self.model.dtype)
            processors = None
            if batch_bias and any(batch_bias) and alpha_gate > 0:
                bias = self.build_bias_matrix(batch_bias, alpha_gate,
                                              word_weights_per_item=batch_weights,
                                              bare_only=bare_only)
                processors = [HotwordBiasProcessor(bias)]
            try:
                generated = self.model.generate(
                    input_features=inputs["input_features"],
                    attention_mask=inputs.get("attention_mask"),
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    do_sample=False,
                    language=language,
                    task="transcribe",
                    logits_processor=processors,
                    return_timestamps=False,
                )
            except TypeError:
                # Older transformers: no language/task kwargs on generate.
                generated = self.model.generate(
                    input_features=inputs["input_features"],
                    attention_mask=inputs.get("attention_mask"),
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    do_sample=False,
                    logits_processor=processors,
                    return_timestamps=False,
                )
            texts = self.processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
            hyps.extend(tokenize_fn(t) for t in texts)
        return hyps, time.time() - t0

    def rtf(self, waveforms: list[np.ndarray], elapsed_s: float) -> float:
        """Compute the real-time factor of a transcription pass.

        Args:
            waveforms: Audio that was transcribed.
            elapsed_s: Wall seconds the pass took.

        Returns:
            elapsed / total audio duration.
        """
        total_s = sum(float(np.asarray(w).size) for w in waveforms) / 16000.0
        return elapsed_s / max(1e-9, total_s)