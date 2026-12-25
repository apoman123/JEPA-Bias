"""Faithful AFG-Bias mechanism adaptation for frozen Whisper-large-v3.

ROLE IN THE PAPER (WS-C C4.1, 2026-12-25): SUPERSEDED as headline baseline.
The arm ``afgbias_whisper`` results are DEVIATION/ABLATION evidence -- the
root-cause demonstration of the learned-space (~1.3-2.8k words) data-scale
limitation vs web-scale adapter geometry (EN recall-inert 0.117-0.140; zh
converts 0.413@N=100 with retr@5 0.77; 3 seeds) -- and they directly motivate
the WS-A faithful reproduction on the original backbones. See
docs/AFG_BIAS_WHISPER_ADAPTATION.md (status banner) and
docs/V2_2_PIVOT_EXPERIMENT_PLAN.md §0.1-0.2.

Implements the AFG-Bias mechanism (Interspeech 2026 wu26i) on Whisper, solving
the cross-modal-space challenge: Whisper has no LLM-ASR adapter space, so the
shared acoustic/text metric space that CAR (Eq. 1-2) requires is *learned* via
two contrastive projectors (acoustic: frozen encoder last-hidden -> 256-d;
text: frozen decoder token embeddings -> 256-d), trained on TTS-rendered and
inserted-span hotword pairs restricted to TRAIN-block + distractor words
(word-list isolation preserved).

Components (paper-faithful unless noted):
  * CAR scoring: token-level sliding-window max cosine (Eq. 1) + max-mean
    (Eq. 2), top-K=5, on L2-normalized projected frames/embeddings.
  * HotwordBiasModule: per-hotword unidirectional LSTM over subwords -> H;
    C = LayerNorm(H + HotWordAttn(H, A)); g_t = AcousticAttn(h_t, A);
    p_t = sigmoid(GateMLP(h_t (x) g_t)); bias z = W_vocab(p_t * C_sum) +
    b_vocab with C_sum = sum_k C_k (linearity-equivalent to summing
    per-hotword projections; K-aggregation interpretation, see design doc).
  * Training: L_hw = CE at hotword-aligned teacher-forced positions (raw
    projection, pre-mask/pre-ReLU) + 0.2 * L_gate = BCE(p_t, g_t); backbone
    and projectors frozen; module trained.
  * Inference: logits fusion scores += alpha * M ⊙ ReLU(z) with sparse mask M
    over top-K hotword subword token ids; decoder hidden state h_t captured
    via forward hook (1:1 aligned with logits-processor calls, verified).

Documented deviations: see docs/AFG_BIAS_WHISPER_ADAPTATION.md.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODER_FRAMES = 1500          # Whisper encoder output frames for 30 s
ENCODER_FPS = 50.0             # 1500 frames / 30 s
D_DEC = 1280                   # Whisper-large-v3 hidden dim
D_MODEL = 256                  # AFG HotwordModule inner dim (paper)
VOCAB_SIZE = 51866             # Whisper vocab
EOS_ID = 50257
PROMPT_LEN = 4                 # [startoftranscript, lang, task, notimestamps]


def l2n(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Row-wise L2 normalization.

    Args:
        x: (..., d) tensor.

    Returns:
        Same-shape tensor with unit-norm rows.
    """
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def valid_frames(dur_s: float) -> int:
    """Number of encoder frames carrying speech for an utterance.

    Args:
        dur_s: Audio duration in seconds.

    Returns:
        min(1500, round(dur_s * 50)) -- the encoder always emits 1500 frames
        (30 s zero-padded mel); trailing frames are padding artifacts.
    """
    return int(min(ENCODER_FRAMES, max(1, round(dur_s * ENCODER_FPS))))


@dataclass
class AfgConfig:
    """Hyperparameters for the Whisper AFG-Bias adaptation.

    Attributes:
        d_model: HotwordModule inner dim (paper: 256).
        n_heads: Attention heads for HotWordAttn / AcousticAttn.
        top_k: CAR retrieval K (paper: 5).
        tau: Per-subword acoustic receptive field in Whisper encoder frames
            (50 fps). Paper tau=3 is in adapter units; recalibrated per
            language (see calibrate_tau).
        lambda_gate: L_gate weight (paper: 0.2).
        proj_hidden: Projector MLP hidden width.
        contrastive_temp: InfoNCE temperature.
        n_distractors_train: Distractors per training candidate list.
        module_lr / module_epochs / module_batch: Module training schedule.
        proj_lr / proj_epochs / proj_batch: Projector training schedule.
    """

    d_model: int = D_MODEL
    n_heads: int = 4
    top_k: int = 5
    tau: int = 6
    lambda_gate: float = 0.2
    proj_hidden: int = 512
    contrastive_temp: float = 0.1
    n_distractors_train: int = 19
    proj_lr: float = 1e-3
    proj_epochs: int = 12
    proj_batch: int = 256
    module_lr: float = 5e-4
    module_epochs: int = 8
    module_batch: int = 16
    seed: int = 20261224


class CrossModalProjector(nn.Module):
    """1280 -> hidden -> 256 MLP projector (acoustic or text side).

    Args:
        d_in: Input dim (Whisper encoder hidden or decoder embedding dim).
        cfg: AfgConfig (uses proj_hidden, d_model).
    """

    def __init__(self, d_in: int, cfg: AfgConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, cfg.proj_hidden),
            nn.GELU(),
            nn.Linear(cfg.proj_hidden, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project + per-vector L2 normalize.

        Args:
            x: (..., d_in).

        Returns:
            (..., d_model) L2-normalized.
        """
        return l2n(self.net(x))


class HotwordBiasModule(nn.Module):
    """AFG-Bias HotwordModule on Whisper (paper §2.3-2.4, inner dim 256).

    Forward pieces (used separately by training and inference):
      * encode_hotwords: per-hotword unidirectional LSTM over subword
        embeddings -> contextualized H (K x d)  [paper: LSTM over top-K].
      * enhance: C = LayerNorm(H + HotWordAttn(H, A)).
      * gate: g_t = AcousticAttn(q_proj(h_t), A); p_t = sigmoid(GateMLP(h_t ⊕ g_t)).
      * bias_logits: z = W_vocab(p_t * C_sum) + b_vocab, C_sum = sum_k C_k.
    """

    def __init__(self, cfg: AfgConfig, vocab_size: int = VOCAB_SIZE,
                 d_dec: int = D_DEC):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.lstm = nn.LSTM(d, d, num_layers=1, batch_first=True)
        self.ln_c = nn.LayerNorm(d)
        self.hw_attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.q_proj = nn.Linear(d_dec, d)
        self.ac_attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_dec + d, d), nn.ReLU(), nn.Linear(d, 1)
        )
        self.w_vocab = nn.Linear(d, vocab_size, bias=False)
        self.b_vocab = nn.Parameter(torch.zeros(vocab_size))

    def encode_hotwords(self, sub_embs: torch.Tensor,
                        sub_lens: torch.Tensor) -> torch.Tensor:
        """Per-hotword LSTM over subword sequences -> contextualized H.

        Args:
            sub_embs: (B, K, Lmax, d) L2-normalized projected subword embeds
                (zero-padded beyond each hotword's length; LSTM is causal so
                padding past length L-1 does not affect the gathered state).
            sub_lens: (B, K) long tensor of subword counts.

        Returns:
            (B, K, d) final LSTM hidden state per hotword.
        """
        b, k, lmax, d = sub_embs.shape
        flat = sub_embs.reshape(b * k, lmax, d)
        out, _ = self.lstm(flat)
        idx = (sub_lens.reshape(b * k, ) - 1).clamp_min(0)
        gathered = out[torch.arange(b * k, device=out.device), idx]
        return gathered.reshape(b, k, d)

    def enhance(self, h: torch.Tensor, a_pad: torch.Tensor,
                a_mask: torch.Tensor) -> torch.Tensor:
        """C = LayerNorm(H + HotWordAttn(H, A)) (paper Eq. 3).

        Args:
            h: (B, K, d) contextualized hotword embeddings.
            a_pad: (B, T, d) projected acoustic frames (padded).
            a_mask: (B, T) bool, True = padding position (ignored).

        Returns:
            (B, K, d).
        """
        attn_out, _ = self.hw_attn(h, a_pad, a_pad, key_padding_mask=a_mask)
        return self.ln_c(h + attn_out)

    def gate(self, h_dec: torch.Tensor, a_pad: torch.Tensor,
             a_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Acoustic-attention + gate (paper Eq. 4-5).

        Args:
            h_dec: (B, Tq, 1280) decoder hidden states (queries).
            a_pad: (B, T, d) acoustic context.
            a_mask: (B, T) bool padding mask.

        Returns:
            (g (B, Tq, d), p (B, Tq, 1) sigmoid gate values).
        """
        h_dec = h_dec.float()  # hook captures fp16 decoder states
        q = self.q_proj(h_dec)
        g, _ = self.ac_attn(q, a_pad, a_pad, key_padding_mask=a_mask)
        p = torch.sigmoid(self.gate_mlp(torch.cat([h_dec, g], dim=-1)))
        return g, p

    def bias_logits(self, p: torch.Tensor, c_sum: torch.Tensor) -> torch.Tensor:
        """Raw vocabulary projection z = W_vocab(p * C_sum) + b_vocab (Eq. 6).

        Args:
            p: (B, Tq, 1) gate values.
            c_sum: (B, d) summed enhanced hotword features.

        Returns:
            (B, Tq, V) raw (pre-mask, pre-ReLU) bias logits.
        """
        return self.w_vocab(p * c_sum.unsqueeze(1)) + self.b_vocab


# --------------------------------------------------------------------------
# CAR scoring (paper Eq. 1-2), vectorized over candidates
# --------------------------------------------------------------------------

def car_scores(a: torch.Tensor, cand_embs: torch.Tensor,
               cand_lens: torch.Tensor, tau: int) -> torch.Tensor:
    """AFG-Bias CAR scores (Eq. 1-2) for one utterance.

    S_i(p) = max_{0<=k<tau} cos(E_s[p + i*tau + k], E_h[i]);
    score(w) = (1/L) * sum_i max_p S_i(p), p over valid offsets.

    Args:
        a: (T, d) L2-normalized projected acoustic frames (valid only).
        cand_embs: (N, Lmax, d) L2-normalized subword embeddings (padded).
        cand_lens: (N,) long subword counts (>= 1).
        tau: Per-subword receptive field in frames. If T < Lmax*tau the
            window is rescaled (tau_eff = max(1, T // Lmax)) so every
            candidate window fits (documented degenerate-audio fallback).

    Returns:
        (N,) float scores.
    """
    t, n, lmax, _ = a.shape[0], cand_embs.shape[0], cand_embs.shape[1], a.shape[1]
    if n == 0:
        return torch.zeros(0, device=a.device)
    tau_eff = min(tau, max(1, t // max(1, lmax)))
    if t <= tau_eff:
        # Utterance shorter than one subword window: global max per subword.
        sim = a @ cand_embs.reshape(n * lmax, -1).t()
        sim = sim.reshape(t, n, lmax)
        m = sim.max(dim=0).values  # (N, Lmax)
        mask = (torch.arange(lmax, device=a.device)[None, :] <
                cand_lens[:, None])
        return (m * mask).sum(dim=1) / cand_lens.clamp_min(1).float()
    # Full frame x subword cosine matrix.
    sim = torch.einsum("td,nld->tnl", a, cand_embs)  # (T, N, Lmax)
    # Sliding max over tau: pooled[r, n, l] = max_k sim[r + k, n, l].
    pooled = sim.unfold(0, tau_eff, 1).max(dim=-1).values  # (T-tau+1, N, Lmax)
    scores = torch.zeros(n, device=a.device)
    p_max = t - tau_eff  # max pooled row index
    for l in range(lmax):
        # Subword l at offset p reads pooled row r = p + l*tau_eff; valid
        # offsets p for candidate n satisfy p <= P_n = T - L_n * tau_eff.
        lo = l * tau_eff
        q = p_max - lo + 1  # pooled rows available for this l
        if q <= 0:
            continue
        seg = pooled[lo:lo + q, :, l]  # (q, N); seg[j] <-> offset p = j
        p_lim = (t - cand_lens * tau_eff).clamp_min(0)  # (N,)
        p_grid = torch.arange(q, device=a.device)
        valid = (p_grid[:, None] <= p_lim[None, :]) & (cand_lens[None, :] > l)
        seg = seg.masked_fill(~valid, float("-inf"))
        m_l = seg.max(dim=0).values  # (N,)
        scores = scores + torch.where(torch.isfinite(m_l), m_l,
                                      torch.zeros_like(m_l))
    return scores / cand_lens.clamp_min(1).float()


# --------------------------------------------------------------------------
# Text-side embeddings (frozen decoder embed_tokens -> projector)
# --------------------------------------------------------------------------

def word_subword_ids(tokenizer, word: str, bare_only: bool = True) -> list[int]:
    """Bare-encoding subword token ids for a hotword (CAR text side).

    Args:
        tokenizer: Whisper tokenizer.
        word: Hotword string.
        bare_only: True = bare encoding only (zh convention; EN CAR side also
            uses bare -- the fusion mask separately unions the space-prefixed
            variant per harness convention).

    Returns:
        List of token ids (possibly empty for unencodable strings).
    """
    ids = tokenizer(word, add_special_tokens=False)["input_ids"]
    return [int(i) for i in ids]


class TextEmbeddingIndex:
    """Caches projected subword embeddings for a fixed word pool.

    Args:
        embed_tokens: Frozen decoder nn.Embedding (V, 1280).
        proj_t: Frozen trained text projector.
        tokenizer: Whisper tokenizer.
        bare_only: Encoding convention (True for zh and EN CAR side).
    """

    def __init__(self, embed_tokens: nn.Embedding, proj_t: nn.Module,
                 tokenizer, bare_only: bool = True):
        self.embed = embed_tokens
        self.proj = proj_t
        self.tok = tokenizer
        self.bare_only = bare_only
        self._cache: dict[str, torch.Tensor] = {}
        self._ids: dict[str, list[int]] = {}

    def ids(self, word: str) -> list[int]:
        """Subword ids for a word (cached)."""
        if word not in self._ids:
            self._ids[word] = word_subword_ids(self.tok, word, self.bare_only)
        return self._ids[word]

    def get(self, word: str, device: torch.device) -> torch.Tensor | None:
        """Projected L2-normalized subword embeddings (L, d) or None.

        Args:
            word: Hotword string.
            device: Target device.

        Returns:
            (L, d) tensor, or None when the word has no subword ids.
        """
        if word in self._cache:
            return self._cache[word].to(device)
        ids = self.ids(word)
        if not ids:
            return None
        with torch.no_grad():
            rows = self.embed(torch.tensor(ids, device=device))
            emb = self.proj(rows.float()).to(device)
        self._cache[word] = emb.cpu()
        return emb

    def batch(self, words: Sequence[str], device: torch.device
              ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad a word batch into (N, Lmax, d) embeddings + (N,) lengths.

        Args:
            words: Candidate words.
            device: Target device.

        Returns:
            Padded L2-normalized embeddings and subword lengths.
        """
        embs, lens = [], []
        for w in words:
            e = self.get(w, device)
            if e is None:
                e = torch.zeros(1, D_MODEL, device=device)
            embs.append(e)
            lens.append(len(self.ids(w)) or 1)
        if not words:
            return torch.zeros(0, 1, D_MODEL, device=device), \
                torch.zeros(0, dtype=torch.long, device=device)
        lmax = max(e.shape[0] for e in embs)
        out = torch.zeros(len(words), lmax, D_MODEL, device=device)
        for i, e in enumerate(embs):
            out[i, : e.shape[0]] = e
        return out, torch.tensor(lens, device=device, dtype=torch.long)


# --------------------------------------------------------------------------
# Training references (teacher forcing targets + hotword positions)
# --------------------------------------------------------------------------

def build_training_reference(lang: str, item: dict, tokenizer,
                             seg_durations: dict[str, float] | None = None,
                             ) -> dict | None:
    """Corrected reference text + hotword char span for one train item.

    Mirrors the harness corrected-reference construction: the hotword is
    inserted at the uniform-rate-estimated position (span start / duration).

    Args:
        lang: "en" or "zh".
        item: Insertion-set item meta (text, word, pos_span_s, meta.per_occurrence).
        tokenizer: Whisper tokenizer (for offset mapping later).
        seg_durations: Optional segment-id -> duration map (fallback: item meta).

    Returns:
        Dict with ref_text, hw_start, hw_end (char spans), or None when the
        item has no usable hotword occurrence.
    """
    text = item.get("text", "")
    word = item.get("word")
    if not word:
        return None
    # Locate the positive occurrence span.
    span = item.get("pos_span_s")
    occ = (item.get("meta") or {}).get("per_occurrence") or []
    pos_occ = [o for o in occ if o.get("kind") == "pos" and o.get("word")]
    if pos_occ:
        word = pos_occ[0]["word"]
        span = [pos_occ[0]["start_s"], pos_occ[0]["end_s"]]
    elif not span:
        return None
    dur = None
    sid = item.get("seg_id")
    if seg_durations and sid in seg_durations:
        dur = seg_durations[sid]
    if dur is None:
        dur = float(item.get("audio_dur_s") or 4.0)
    if not span or dur <= 0:
        return None
    pos_frac = min(1.0, max(0.0, float(span[0]) / dur))
    if lang == "en":
        from whisper_asr import tokenize_words
        base = tokenize_words(text)
        idx = int(round(pos_frac * len(base)))
        ref_words = base[:idx] + [word.lower()] + base[idx:]
        ref_text = " ".join(ref_words)
        prefix = " ".join(ref_words[:idx])
        hw_start = len(prefix) + (1 if idx > 0 and prefix else 0)
    else:
        import zh_lang
        base = zh_lang.tokenize_zh(text)
        idx = int(round(pos_frac * len(base)))
        ref_chars = base[:idx] + list(word) + base[idx:]
        ref_text = "".join(ref_chars)
        hw_start = sum(len(c) for c in ref_chars[:idx])
    hw_end = hw_start + len(word)
    if hw_end > len(ref_text):
        return None
    return {"ref_text": ref_text, "hw_start": hw_start, "hw_end": hw_end}


def tokenize_reference(lang: str, ref: dict, tokenizer) -> dict | None:
    """Tokenize a training reference; mark hotword token positions.

    Uses the fast tokenizer's offset mapping (overlap rule: a token is
    hotword-aligned when its char span intersects the hotword span).

    Args:
        lang: "en" or "zh".
        ref: Output of build_training_reference.
        tokenizer: Whisper tokenizer.

    Returns:
        Dict with ref_ids, hw_positions (indices into ref_ids), or None.
    """
    enc = tokenizer(ref["ref_text"], return_offsets_mapping=True,
                    add_special_tokens=False)
    ids = [int(i) for i in enc["input_ids"]]
    offsets = enc["offset_mapping"]
    hw_pos = [i for i, (s, e) in enumerate(offsets)
              if s < ref["hw_end"] and e > ref["hw_start"]]
    if not ids or not hw_pos:
        return None
    return {"ref_ids": ids, "hw_positions": hw_pos}


def decoder_prompt_ids(tokenizer, lang: str) -> list[int]:
    """Full decoder prompt: [startoftranscript, lang, task, notimestamps].

    Args:
        tokenizer: Whisper tokenizer.
        lang: "en" or "zh".

    Returns:
        List of 4 prompt token ids.
    """
    prompt = tokenizer.get_decoder_prompt_ids(
        language=lang, task="transcribe", no_timestamps=True)
    return [EOS_ID] + [int(i) for _, i in sorted(prompt)]


# --------------------------------------------------------------------------
# Feature caching
# --------------------------------------------------------------------------

def encode_waves(model, processor, waves: Sequence[np.ndarray],
                 device: torch.device, batch_size: int = 8
                 ) -> list[torch.Tensor]:
    """Frozen-encoder last-hidden features, valid-frame sliced.

    Mel is zero-padded to 3000 frames exactly as ``generate`` does internally
    (verified bit-identical on the server, transformers 5.27.1).

    Args:
        model: Frozen WhisperForConditionalGeneration.
        processor: WhisperProcessor.
        waves: 1-D float32 waveforms at 16 kHz.
        device: Compute device.
        batch_size: Encoder batch size.

    Returns:
        List of (n_valid, 1280) fp32 CPU tensors.
    """
    out: list[torch.Tensor] = []
    for b in range(0, len(waves), batch_size):
        chunk = [np.asarray(w, dtype=np.float32) for w in waves[b:b + batch_size]]
        try:
            inputs = processor(audio=chunk, sampling_rate=16000, padding=True,
                               return_tensors="pt").to(device)
        except (TypeError, ValueError):
            inputs = processor(raw_speech=chunk, sampling_rate=16000,
                               padding=True, return_tensors="pt").to(device)
        feat = inputs["input_features"].to(model.dtype)
        if feat.shape[-1] < 3000:
            feat = F.pad(feat, (0, 3000 - feat.shape[-1]))
        with torch.no_grad():
            eo = model.model.encoder(input_features=feat).last_hidden_state
        for i, w in enumerate(chunk):
            dur = float(np.asarray(w).size) / 16000.0
            nv = valid_frames(dur)
            out.append(eo[i, :nv].float().cpu())
    return out


def cache_encoder_features(waves: list[np.ndarray], durations: list[float],
                           model, processor, device, out_path: Path,
                           batch_size: int = 8) -> None:
    """Encode + persist per-item valid-frame encoder features (fp16 npz).

    Args:
        waves: Waveforms.
        durations: Per-item durations (seconds).
        model: Frozen Whisper model.
        processor: WhisperProcessor.
        device: Compute device.
        out_path: Destination .npz (feats flat + offsets + n_valid).
        batch_size: Encoder batch size.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feats = encode_waves(model, processor, waves, device, batch_size)
    flat = torch.cat([f.half().reshape(-1) for f in feats])
    offs = np.zeros(len(feats) + 1, dtype=np.int64)
    nv = np.zeros(len(feats), dtype=np.int64)
    for i, f in enumerate(feats):
        offs[i + 1] = offs[i] + f.shape[0] * D_DEC
        nv[i] = f.shape[0]
    np.savez_compressed(out_path, feats=flat.numpy(), offsets=offs, n_valid=nv,
                        durations=np.asarray(durations, dtype=np.float64))


def load_encoder_cache(path: Path) -> tuple[list[torch.Tensor], np.ndarray]:
    """Load cached encoder features.

    Args:
        path: npz written by cache_encoder_features.

    Returns:
        List of (n_valid, 1280) fp32 CPU tensors + durations array.
    """
    blob = np.load(path)
    flat, offs, nv = blob["feats"], blob["offsets"], blob["n_valid"]
    feats = [torch.from_numpy(flat[offs[i]:offs[i + 1]]).reshape(-1, D_DEC).float()
             for i in range(len(nv))]
    return feats, blob["durations"]


# --------------------------------------------------------------------------
# Projector training (contrastive InfoNCE)
# --------------------------------------------------------------------------

def _pool_span(feats: torch.Tensor, proj_a: nn.Module, s0: int, s1: int
               ) -> torch.Tensor:
    """Span-pooled acoustic vector: project frames, L2 per frame, mean, L2.

    Args:
        feats: (T, 1280) raw encoder features (valid frames).
        proj_a: Frozen-during-use acoustic projector.
        s0: Start frame index (inclusive).
        s1: End frame index (exclusive).

    Returns:
        (d_model,) pooled vector.
    """
    s0 = max(0, min(s0, feats.shape[0] - 1))
    s1 = max(s0 + 1, min(s1, feats.shape[0]))
    frames = proj_a(feats[s0:s1])
    return l2n(frames.mean(dim=0))


def train_projectors(pairs: list[dict], feats: list[torch.Tensor],
                     proj_a: CrossModalProjector, proj_t: CrossModalProjector,
                     embed_tokens: nn.Embedding, tokenizer, cfg: AfgConfig,
                     device: torch.device, val_pairs: list[dict] | None = None,
                     log: Callable[[str], None] = print) -> dict:
    """Contrastive (InfoNCE) training of the acoustic/text projectors.

    Positive pair: (span-pooled acoustic vector, mean-pooled subword text
    vector). Negatives: in-batch other words; duplicate-word pairs are masked
    out of the denominator. Symmetric cross-entropy, temperature cfg.

    Args:
        pairs: List of {"feat_idx": int, "word": str, "span": (s0, s1)|None}.
        feats: Cached encoder features per pair index.
        proj_a / proj_t: Projectors (trained in place).
        embed_tokens: Frozen decoder embedding table.
        tokenizer: Whisper tokenizer.
        cfg: AfgConfig.
        device: Compute device.
        val_pairs: Optional held-out pairs for AUC monitoring.
        log: Logging callable.

    Returns:
        Training history dict (losses, val AUCs).
    """
    t0 = time.time()
    seed = cfg.seed
    torch.manual_seed(seed)
    np.random.default_rng(seed)
    proj_a.to(device)
    proj_t.to(device)
    params = list(proj_a.parameters()) + list(proj_t.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.proj_lr)

    # Precompute text vectors on CPU (frozen embeddings; projector applied on
    # the fly so gradients flow).
    def text_vec(word: str) -> torch.Tensor:
        ids = word_subword_ids(tokenizer, word)
        if not ids:
            return None
        with torch.no_grad():
            rows = embed_tokens(torch.tensor(ids, device=device))
        return l2n(proj_t(rows.float())).mean(dim=0)

    def ac_vec(pair: dict) -> torch.Tensor:
        f = feats[pair["feat_idx"]]
        if pair.get("span"):
            s0, s1 = pair["span"]
            s0f, s1f = int(s0 * ENCODER_FPS), int(math.ceil(s1 * ENCODER_FPS))
        else:
            s0f, s1f = 0, f.shape[0]
        return _pool_span(f.to(device), proj_a, s0f, s1f)

    # Pre-filter unencodable words.
    pairs = [p for p in pairs if word_subword_ids(tokenizer, p["word"])]
    rng = np.random.default_rng(seed)
    history: list[dict] = []
    n = cfg.proj_batch
    for epoch in range(cfg.proj_epochs):
        order = rng.permutation(len(pairs))
        total_loss, n_batches = 0.0, 0
        for i in range(0, len(order), n):
            batch = [pairs[j] for j in order[i:i + n]]
            ac = torch.stack([ac_vec(p) for p in batch])          # (B, d)
            tx = torch.stack([text_vec(p["word"]) for p in batch])  # (B, d)
            words = [p["word"] for p in batch]
            wid: dict[str, int] = {}
            wids = []
            for w in words:
                wid.setdefault(w, len(wid))
                wids.append(wid[w])
            wt = torch.tensor(wids, device=device)
            neg_mask = (wt[:, None] == wt[None, :])
            neg_mask.fill_diagonal_(False)
            logits = ac @ tx.t() / cfg.contrastive_temp
            logits = logits.masked_fill(neg_mask, float("-inf"))
            labels = torch.arange(len(batch), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) +
                          F.cross_entropy(logits.t(), labels))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        rec = {"epoch": epoch, "loss": total_loss / max(1, n_batches),
               "elapsed_s": round(time.time() - t0, 1)}
        if val_pairs is not None and epoch % 2 == 1:
            rec["val_auc"] = _retrieval_auc(val_pairs, feats, proj_a, proj_t,
                                            embed_tokens, tokenizer, device)
        history.append(rec)
        log(f"[afgb] proj epoch {epoch}: loss={rec['loss']:.4f}"
            + (f" val_auc={rec.get('val_auc', float('nan')):.4f}"
               if "val_auc" in rec else ""))
    return {"history": history, "elapsed_s": time.time() - t0}


def _retrieval_auc(pairs: list[dict], feats: list[torch.Tensor],
                   proj_a: nn.Module, proj_t: nn.Module,
                   embed_tokens: nn.Embedding, tokenizer,
                   device: torch.device, n_neg: int = 20) -> float:
    """Deployment-matched retrieval AUC on a held-out pair set.

    For each pair: score the true word vs n_neg random distractor words on the
    SAME audio (CAR Eq. 1-2 with tau from cfg default); AUC = P(true > neg).

    Args:
        pairs: Held-out pairs (feat_idx, word, span).
        feats: Encoder features.
        proj_a / proj_t: Projectors.
        embed_tokens: Frozen embeddings.
        tokenizer: Whisper tokenizer.
        device: Compute device.
        n_neg: Distractors per pair.

    Returns:
        AUC in [0, 1].
    """
    cfg = AfgConfig()
    vocab_pool = sorted(_GLOBAL_POOL) if _GLOBAL_POOL else \
        sorted({p["word"] for p in pairs})
    rng = np.random.default_rng(cfg.seed)
    idx_t, idx_s = [], []
    tix = TextEmbeddingIndex(embed_tokens, proj_t, tokenizer)
    with torch.no_grad():
        for p in pairs:
            f = feats[p["feat_idx"]].to(device)
            if p.get("span"):
                a = l2n(proj_a(f))  # full-utterance frames (deployment-matched)
            else:
                a = l2n(proj_a(f))
            word = p["word"]
            negs = [w for w in rng.choice(vocab_pool, size=n_neg * 2,
                                          replace=True) if w != word][:n_neg]
            cands = [word] + negs
            embs, lens = tix.batch(cands, device)
            sc = car_scores(a, embs, lens, cfg.tau)
            idx_t.append(sc[0].item())
            idx_s.extend(sc[1:].tolist())
    # Rank-based AUC (ties -> 0.5).
    ts = np.asarray(idx_t)
    ss = np.asarray(idx_s)
    allv = np.concatenate([ts, ss])
    ranks = scipy_rankdata(allv)
    n_t = len(ts)
    auc = (ranks[:n_t].sum() - n_t * (n_t + 1) / 2) / (n_t * len(ss))
    return float(auc)


def scipy_rankdata(x: np.ndarray) -> np.ndarray:
    """Average-rank transform (ties get mean rank), 1-based.

    Args:
        x: 1-D array.

    Returns:
        Rank array same shape as x.
    """
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


# --------------------------------------------------------------------------
# tau calibration
# --------------------------------------------------------------------------

def calibrate_tau(cal_pairs: list[dict], feats: list[torch.Tensor],
                  proj_a: nn.Module, proj_t: nn.Module,
                  embed_tokens: nn.Embedding, tokenizer,
                  device: torch.device,
                  grid: Sequence[int] = (3, 4, 5, 6, 8, 10, 12, 14),
                  log: Callable[[str], None] = print) -> dict:
    """Pick tau by deployment-matched retrieval AUC on the TRAIN split.

    Args:
        cal_pairs: Held-out TRAIN-block pairs (word + audio span).
        feats: Encoder features.
        proj_a / proj_t: Trained projectors (frozen).
        embed_tokens: Frozen embeddings.
        tokenizer: Whisper tokenizer.
        device: Compute device.
        grid: Candidate tau values (Whisper encoder frames, 50 fps).
        log: Logging callable.

    Returns:
        {"grid": [...], "aucs": [...], "tau": int, "auc": float}.
    """
    results = []
    for tau in grid:
        aucs = []
        for p in cal_pairs:
            aucs.append(_pair_auc(p, feats, proj_a, proj_t, embed_tokens,
                                  tokenizer, device, tau))
        results.append({"tau": tau, "auc": float(np.mean(aucs))})
        log(f"[afgb] tau={tau}: retrieval AUC={results[-1]['auc']:.4f}")
    best = max(results, key=lambda r: r["auc"])
    return {"grid": list(grid), "results": results, "tau": best["tau"],
            "auc": best["auc"]}


def _pair_auc(p: dict, feats, proj_a, proj_t, embed_tokens, tokenizer,
              device, tau: int, n_neg: int = 20) -> float:
    """Per-pair retrieval AUC (true word vs random distractors, same audio).

    Args:
        p: Pair dict (feat_idx, word, span).
        feats: Encoder features.
        proj_a / proj_t: Projectors.
        embed_tokens: Frozen embeddings.
        tokenizer: Whisper tokenizer.
        device: Compute device.
        tau: Receptive field in frames.
        n_neg: Distractor count.

    Returns:
        AUC (0.5 when degenerate).
    """
    cfg = AfgConfig()
    import zlib
    rng = np.random.default_rng(cfg.seed + zlib.crc32(p["word"].encode()) % 10000)
    f = feats[p["feat_idx"]].to(device)
    a = l2n(proj_a(f))
    word = p["word"]
    negs = [w for w in rng.choice(_GLOBAL_POOL, size=n_neg * 2, replace=True)
            if w != word][:n_neg]
    if not negs:
        return 0.5
    tix = TextEmbeddingIndex(embed_tokens, proj_t, tokenizer)
    with torch.no_grad():
        embs, lens = tix.batch([word] + negs, device)
        sc = car_scores(a, embs, lens, tau)
    s = sc.tolist()
    return float(np.mean([1.0 if s[0] > x else 0.5 if s[0] == x else 0.0
                          for x in s[1:]]))


_GLOBAL_POOL: list[str] = []  # set by the runner before calibration


# --------------------------------------------------------------------------
# HotwordModule training (L_hw + lambda * L_gate, paper §2.4)
# --------------------------------------------------------------------------

def train_module(items: list[dict], feats: list[torch.Tensor],
                 proj_a: nn.Module, proj_t: nn.Module,
                 embed_tokens: nn.Embedding, tokenizer,
                 hdec_cache: list[torch.Tensor], ref_cache: list[dict],
                 module: HotwordBiasModule, cfg: AfgConfig,
                 device: torch.device, word_pool: list[str],
                 val_idx: list[int] | None = None,
                 log: Callable[[str], None] = print) -> dict:
    """Train the HotwordModule with frozen backbone + frozen projectors.

    Per item: CAR retrieves top-K from [true hotword + distractors]; H via
    per-hotword LSTM; C via HotWordAttn; teacher-forced decoder hidden states
    (cached) drive the gate; L_hw = CE at hotword positions (retrieval-
    conditional: items whose true hotword is NOT in top-K contribute only
    L_gate); L_gate = BCE over all positions. L = L_hw + lambda_gate * L_gate.

    Args:
        items: Train item metas (word field = true hotword).
        feats: Cached encoder features.
        proj_a / proj_t: Frozen trained projectors.
        embed_tokens: Frozen decoder embeddings.
        tokenizer: Whisper tokenizer.
        hdec_cache: Cached teacher-forced decoder hidden states per item,
            (T_dec, 1280) fp32 CPU tensors.
        ref_cache: Per item {"ref_ids": [...], "hw_positions": [...]}
            (positions into ref_ids; predicting hidden = PROMPT_LEN + j - 1).
        module: HotwordBiasModule (trained in place).
        cfg: AfgConfig.
        device: Compute device.
        word_pool: Distractor sampling pool (train-block + distractors).
        val_idx: Optional held-out item indices for validation monitoring.
        log: Logging callable.

    Returns:
        History dict.
    """
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    module.to(device)
    for p in proj_a.parameters():
        p.requires_grad_(False)
    for p in proj_t.parameters():
        p.requires_grad_(False)
    params = [p for p in module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.module_lr)
    tix = TextEmbeddingIndex(embed_tokens, proj_t, tokenizer)
    tau = cfg.tau
    k = cfg.top_k
    rng = np.random.default_rng(cfg.seed)

    # Precompute acoustic contexts A (projected valid frames) on device.
    a_list = [l2n(proj_a(f.to(device))) for f in feats]

    def item_batch(idxs: list[int], epoch: int) -> dict | None:
        """Collate a minibatch; returns None when empty."""
        b = len(idxs)
        tmax = max(a_list[i].shape[0] for i in idxs)
        a_pad = torch.zeros(b, tmax, D_MODEL, device=device)
        a_mask = torch.ones(b, tmax, dtype=torch.bool, device=device)
        for r, i in enumerate(idxs):
            a_pad[r, : a_list[i].shape[0]] = a_list[i]
            a_mask[r, : a_list[i].shape[0]] = False
        tdec_max = max(hdec_cache[i].shape[0] for i in idxs)
        h_pad = torch.zeros(b, tdec_max, D_DEC, device=device)
        dec_mask = torch.ones(b, tdec_max, dtype=torch.bool, device=device)
        g_lab = torch.zeros(b, tdec_max, device=device)
        dec_valid = torch.zeros(b, tdec_max, dtype=torch.bool, device=device)
        hw_idx = torch.full((b, 16), -1, dtype=torch.long, device=device)
        hw_tgt = torch.full((b, 16), -100, dtype=torch.long, device=device)
        hw_valid = torch.zeros(b, 16, dtype=torch.bool, device=device)
        sub_words: list[list[str]] = []
        sub_lens: list[list[int]] = []
        retrieval_hits = 0
        for r, i in enumerate(idxs):
            hdec_cache_i = hdec_cache[i].to(device)
            tdec = hdec_cache_i.shape[0]
            h_pad[r, :tdec] = hdec_cache_i
            dec_valid[r, :tdec] = True
            ref = ref_cache[i]
            # Gate labels: predicting hidden for ref token j is PROMPT_LEN+j-1.
            for j in ref["hw_positions"]:
                gi = PROMPT_LEN + j - 1
                if 0 <= gi < tdec:
                    g_lab[r, gi] = 1.0
            # Candidate list: true hotword + distractors (seeded per epoch).
            true_w = items[i]["word"]
            erng = np.random.default_rng(cfg.seed + 1000 * epoch + i)
            dist = [w for w in erng.choice(word_pool,
                                           size=cfg.n_distractors_train * 3,
                                           replace=True).tolist()
                    if w != true_w][: cfg.n_distractors_train]
            cands = [true_w] + dist
            with torch.no_grad():
                embs, lens = tix.batch(cands, device)
                sc = car_scores(a_list[i], embs, lens, tau)
            topk = torch.topk(sc, min(k, len(cands))).indices.tolist()
            if true_w in [cands[t] for t in topk]:
                retrieval_hits += 1
            # L_hw targets at hotword positions (retrieval-conditional).
            if true_w in [cands[t] for t in topk]:
                for jj, j in enumerate(ref["hw_positions"][:16]):
                    gi = PROMPT_LEN + j - 1
                    if 0 <= gi < tdec:
                        hw_idx[r, jj] = gi
                        hw_tgt[r, jj] = ref["ref_ids"][j]
                        hw_valid[r, jj] = True
            sw = [cands[t] for t in topk]
            sub_words.append(sw)
            sub_lens.append([len(tix.ids(w)) or 1 for w in sw])
        # Pad hotword axis to K; subword axis to the batch-max subword count.
        kmax = k
        lmax_sub = 1
        for r in range(b):
            for w in sub_words[r][:kmax]:
                lmax_sub = max(lmax_sub, len(tix.ids(w)) or 1)
        sub_pad = torch.zeros(b, kmax, lmax_sub, D_MODEL, device=device)
        sub_len = torch.zeros(b, kmax, dtype=torch.long, device=device)
        for r in range(b):
            for c, w in enumerate(sub_words[r][:kmax]):
                e = tix.get(w, device)
                if e is None:
                    continue
                sub_pad[r, c, : e.shape[0]] = e
                sub_len[r, c] = e.shape[0]
        return {"a_pad": a_pad, "a_mask": a_mask, "h_pad": h_pad,
                "dec_mask": dec_mask, "g_lab": g_lab, "dec_valid": dec_valid,
                "hw_idx": hw_idx, "hw_tgt": hw_tgt, "hw_valid": hw_valid,
                "sub_pad": sub_pad, "sub_len": sub_len,
                "retrieval_hits": retrieval_hits, "b": b}

    history = []
    n = cfg.module_batch
    for epoch in range(cfg.module_epochs):
        order = rng.permutation(len(items))
        module.train()
        tot_hw, tot_gate, tot, nb, rh = 0.0, 0.0, 0.0, 0, 0
        for i0 in range(0, len(order), n):
            batch = item_batch(order[i0:i0 + n].tolist(), epoch)
            if batch is None:
                continue
            H = module.encode_hotwords(batch["sub_pad"], batch["sub_len"])
            C = module.enhance(H, batch["a_pad"], batch["a_mask"])
            c_sum = C.sum(dim=1)
            _, p = module.gate(batch["h_pad"], batch["a_pad"], batch["a_mask"])
            p = p * batch["dec_valid"].unsqueeze(-1)  # zero out padding
            # L_hw at hotword positions (raw projection, pre-mask/ReLU).
            z = module.bias_logits(p, c_sum)  # (B, T, V)
            flat_valid = batch["hw_valid"].reshape(-1)
            rows = flat_valid.nonzero(as_tuple=True)[0] // 16  # hw axis width
            cols = flat_valid.nonzero(as_tuple=True)[0] % 16
            z_hw = z[rows, batch["hw_idx"].reshape(-1)[rows * 16 + cols]]
            tgt = batch["hw_tgt"].reshape(-1)[rows * 16 + cols]
            loss_hw = (F.cross_entropy(z_hw, tgt) if tgt.numel() > 0
                       else torch.zeros((), device=device))
            # L_gate: weighted BCE over valid positions (pos_weight applied
            # manually -- F.binary_cross_entropy has no pos_weight kwarg).
            n_pos = batch["g_lab"].sum().clamp(min=1.0)
            pos_w = ((batch["dec_valid"].sum() - n_pos) / n_pos).clamp(max=20.0)
            p_v = p.squeeze(-1)[batch["dec_valid"]].clamp(1e-6, 1 - 1e-6)
            g_v = batch["g_lab"][batch["dec_valid"]]
            bce = F.binary_cross_entropy(p_v, g_v, reduction="none")
            w = torch.where(g_v > 0.5, pos_w.to(bce.dtype),
                            torch.ones_like(bce))
            loss_gate = (bce * w).mean()
            loss = loss_hw + cfg.lambda_gate * loss_gate
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_hw += loss_hw.item()
            tot_gate += loss_gate.item()
            tot += loss.item()
            nb += 1
            rh += batch["retrieval_hits"]
        rec = {"epoch": epoch, "loss_hw": tot_hw / max(1, nb),
               "loss_gate": tot_gate / max(1, nb), "loss": tot / max(1, nb),
               "retrieval_at_k": rh / max(1, len(items)),
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        log(f"[afgb] module epoch {epoch}: L_hw={rec['loss_hw']:.4f} "
            f"L_gate={rec['loss_gate']:.4f} retr@{k}={rec['retrieval_at_k']:.3f}")
    return {"history": history, "elapsed_s": time.time() - t0}


# --------------------------------------------------------------------------
# Inference: hook capture + per-step learned-bias logits processor
# --------------------------------------------------------------------------

class DecoderHiddenCapture:
    """Captures decoder last-hidden states via forward hook (1 step = 1 call).

    Verified on the server (transformers 5.27.1): hook captures align 1:1 with
    logits-processor calls; the first capture is the prompt prefill
    (B, PROMPT_LEN, 1280), subsequent captures are (B, 1, 1280).
    """

    def __init__(self, decoder: nn.Module):
        self.decoder = decoder
        self.latest: torch.Tensor | None = None
        self.n_calls = 0
        self._handle = decoder.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        hs = output.last_hidden_state if hasattr(output, "last_hidden_state") \
            else output[0]
        self.latest = hs[:, -1, :]
        self.n_calls += 1

    def remove(self):
        """Detach the hook."""
        self._handle.remove()


class AfgBiasProcessor:
    """Logits processor adding the AFG learned bias: scores += alpha * M*ReLU(z).

    Args:
        capture: DecoderHiddenCapture (reads the current step's h_t).
        module: Trained HotwordBiasModule.
        a_pad: (B, T, d) acoustic contexts.
        a_mask: (B, T) bool padding mask.
        c_sum: (B, d) summed enhanced hotword features.
        mask_dense: (B, V) float 0/1 sparse mask (union of top-K token ids).
        alpha: Fusion scale.
    """

    def __init__(self, capture: DecoderHiddenCapture, module: HotwordBiasModule,
                 a_pad: torch.Tensor, a_mask: torch.Tensor,
                 c_sum: torch.Tensor, mask_dense: torch.Tensor,
                 alpha: float):
        self.capture = capture
        self.module = module
        self.a_pad = a_pad
        self.a_mask = a_mask
        self.c_sum = c_sum
        self.mask = mask_dense
        self.alpha = alpha
        self.n_calls = 0

    def __call__(self, input_ids: torch.Tensor,
                 scores: torch.Tensor) -> torch.Tensor:
        """Add alpha * sparse-masked ReLU bias to the raw logits."""
        self.n_calls += 1
        h = self.capture.latest
        if h is None or h.shape[0] != scores.shape[0]:
            return scores
        with torch.no_grad():
            _, p = self.module.gate(h.unsqueeze(1), self.a_pad, self.a_mask)
            z = self.module.bias_logits(p, self.c_sum)[:, 0, :]  # (B, V)
            bias = torch.relu(z) * self.mask
            out = scores.float() + self.alpha * bias
        return out.to(scores.dtype)


def build_item_state(module: HotwordBiasModule, a: torch.Tensor,
                     topk_words: list[str], tix: TextEmbeddingIndex,
                     tok_ids_fn: Callable[[str], list[int]],
                     device: torch.device) -> dict:
    """Precompute per-item inference state (A, C_sum, sparse mask ids).

    Args:
        module: Trained HotwordBiasModule (frozen).
        a: (T, d) projected L2-normalized acoustic frames (valid).
        topk_words: CAR top-K words for this item.
        tix: Text embedding index.
        tok_ids_fn: Word -> fused token-id list for the bias mask (harness
            convention: EN unions bare + space-prefixed; zh bare-only).
        device: Compute device.

    Returns:
        {"a": (T,d), "c_sum": (d,), "mask_ids": list[int]}.
    """
    with torch.no_grad():
        if topk_words:
            embs, lens = tix.batch(topk_words, device)
            H = module.encode_hotwords(embs.unsqueeze(0), lens.unsqueeze(0))
            C = module.enhance(H, a.unsqueeze(0),
                               torch.zeros(1, a.shape[0], dtype=torch.bool,
                                           device=device))
            c_sum = C.sum(dim=1)[0]
        else:
            c_sum = torch.zeros(D_MODEL, device=device)
        ids: list[int] = []
        for w in topk_words:
            ids.extend(tok_ids_fn(w))
    return {"a": a, "c_sum": c_sum.cpu(), "mask_ids": sorted(set(ids))}


def collate_states(states: list[dict], vocab_size: int,
                   device: torch.device) -> dict:
    """Pad a batch of item states into processor tensors.

    Args:
        states: build_item_state outputs.
        vocab_size: Whisper vocab size.
        device: Compute device.

    Returns:
        {"a_pad": (B,T,d), "a_mask": (B,T) bool, "c_sum": (B,d),
         "mask": (B,V) float}.
    """
    b = len(states)
    tmax = max(s["a"].shape[0] for s in states)
    a_pad = torch.zeros(b, tmax, D_MODEL, device=device)
    a_mask = torch.ones(b, tmax, dtype=torch.bool, device=device)
    c_sum = torch.zeros(b, D_MODEL, device=device)
    mask = torch.zeros(b, vocab_size, device=device)
    for r, s in enumerate(states):
        a = s["a"].to(device)
        a_pad[r, : a.shape[0]] = a
        a_mask[r, : a.shape[0]] = False
        c_sum[r] = s["c_sum"].to(device)
        if s["mask_ids"]:
            mask[r, torch.tensor(s["mask_ids"], device=device)] = 1.0
    return {"a_pad": a_pad, "a_mask": a_mask, "c_sum": c_sum, "mask": mask}


def transcribe_afgbias(model, processor, tokenizer, waves: list[np.ndarray],
                       states: list[dict], alpha: float,
                       module: HotwordBiasModule, lang: str = "en",
                       tokenize_fn: Callable[[str], list[str]] | None = None,
                       batch_size: int = 8, max_new_tokens: int = 128,
                       device: torch.device | None = None) \
        -> tuple[list[list[str]], float, dict]:
    """Frozen-Whisper greedy decode with per-step AFG learned-bias fusion.

    Mirrors whisper_asr.WhisperASR.transcribe (same processor call, generate
    kwargs, batching) but injects the AFG bias via a hook-captured decoder
    hidden state + AfgBiasProcessor instead of the static uniform boost.

    Args:
        model: Frozen Whisper model.
        processor: WhisperProcessor.
        tokenizer: Whisper tokenizer (prompt ids).
        waves: 1-D float32 waveforms.
        states: Per-item build_item_state outputs (aligned with waves).
        alpha: Fusion scale.
        module: Trained HotwordBiasModule.
        lang: "en" or "zh".
        tokenize_fn: Hypothesis tokenizer (default EN tokenize_words).
        batch_size: Decode batch size (harness default 8).
        max_new_tokens: Generation cap (harness default 128).
        device: Compute device (default: model device).

    Returns:
        (hypothesis token lists, wall seconds, diagnostics dict with
        hook/processor alignment counts).
    """
    if tokenize_fn is None:
        from whisper_asr import tokenize_words
        tokenize_fn = tokenize_words
    device = device or next(model.parameters()).device
    t0 = time.time()
    hyps: list[list[str]] = []
    diag = {"hook_calls": 0, "proc_calls": 0, "mismatch_batches": 0}
    prompt = decoder_prompt_ids(tokenizer, lang)
    for b0 in range(0, len(waves), batch_size):
        chunk = waves[b0:b0 + batch_size]
        chunk_states = states[b0:b0 + len(chunk)]
        try:
            inputs = processor(
                audio=[np.asarray(w, dtype=np.float32) for w in chunk],
                sampling_rate=16000, padding=True, return_tensors="pt").to(device)
        except (TypeError, ValueError):
            inputs = processor(
                raw_speech=[np.asarray(w, dtype=np.float32) for w in chunk],
                sampling_rate=16000, padding=True, return_tensors="pt").to(device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(model.dtype)
        any_bias = any(s["mask_ids"] for s in chunk_states) and alpha > 0
        coll = collate_states(chunk_states, VOCAB_SIZE, device) if any_bias \
            else None
        capture = DecoderHiddenCapture(model.model.decoder)
        proc = AfgBiasProcessor(capture, module, coll["a_pad"], coll["a_mask"],
                                coll["c_sum"], coll["mask"], alpha) \
            if any_bias else None
        try:
            generated = model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                language=lang,
                task="transcribe",
                logits_processor=[proc] if proc is not None else None,
                return_timestamps=False,
            )
        except TypeError:
            generated = model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                logits_processor=[proc] if proc is not None else None,
                return_timestamps=False,
            )
        finally:
            capture.remove()
        diag["hook_calls"] += capture.n_calls
        diag["proc_calls"] += proc.n_calls if proc is not None else 0
        if proc is not None and capture.n_calls != proc.n_calls:
            diag["mismatch_batches"] += 1
        texts = processor.tokenizer.batch_decode(generated,
                                                 skip_special_tokens=True)
        hyps.extend(tokenize_fn(t) for t in texts)
    diag["wall_s"] = round(time.time() - t0, 1)
    return hyps, diag["wall_s"], diag


# --------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------

def save_checkpoint(path: Path, cfg: AfgConfig, proj_a: nn.Module,
                    proj_t: nn.Module, module: HotwordBiasModule | None,
                    meta: dict) -> None:
    """Persist projectors (+ module) and config to a single .pt file.

    Args:
        path: Destination file.
        cfg: AfgConfig.
        proj_a / proj_t: Trained projectors.
        module: Trained HotwordBiasModule (None for projector-only ckpts).
        meta: Extra metadata (tau, alpha, language, metrics).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "cfg": asdict(cfg),
        "proj_a": proj_a.state_dict(),
        "proj_t": proj_t.state_dict(),
        "module": module.state_dict() if module is not None else None,
        "meta": meta,
    }, path)


def load_checkpoint(path: Path, device: torch.device,
                    with_module: bool = True) -> tuple[AfgConfig, CrossModalProjector,
                                                       CrossModalProjector,
                                                       HotwordBiasModule | None, dict]:
    """Load a checkpoint written by save_checkpoint.

    Args:
        path: Checkpoint file.
        device: Target device.
        with_module: Whether the checkpoint contains a trained module.

    Returns:
        (cfg, proj_a, proj_t, module_or_None, meta).
    """
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = AfgConfig(**blob["cfg"])
    proj_a = CrossModalProjector(D_DEC, cfg).to(device)
    proj_t = CrossModalProjector(D_DEC, cfg).to(device)
    proj_a.load_state_dict(blob["proj_a"])
    proj_t.load_state_dict(blob["proj_t"])
    module = None
    if with_module and blob.get("module") is not None:
        module = HotwordBiasModule(cfg).to(device)
        module.load_state_dict(blob["module"])
    for p in proj_a.parameters():
        p.requires_grad_(False)
    for p in proj_t.parameters():
        p.requires_grad_(False)
    if module is not None:
        for p in module.parameters():
            p.requires_grad_(False)
        module.eval()
    return cfg, proj_a, proj_t, module, blob.get("meta", {})