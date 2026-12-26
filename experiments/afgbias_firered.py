"""Faithful AFG-Bias reproduction on the ORIGINAL backbone: FireRedASR-LLM.

Paper: "AFG-Bias: Acoustic-Fusion-Gated Biasing for Plug-and-Play Hotword
Customization in LLM-Based ASR" (Interspeech 2026, wu26i, Qifu Technology).
FireRedASR is the paper's PRIMARY backbone, so unlike the superseded Whisper
adaptation (experiments/afgbias_whisper.py, docs/AFG_BIAS_WHISPER_ADAPTATION.md)
NO contrastive cross-modal projector is needed: FireRedASR ships a native
audio-adapter cross-modal space.

Architecture map (paper -> FireRedASR-LLM-L, verified against source):

  * Conformer encoder (16L, d_model 1280, Conv2d subsample 4) on 80-dim
    kaldi-style fbank (10 ms shift -> 100 fps) emits 25 fps frames; the
    released `Adapter` (encoder_projector: Linear(1280*2 -> 3584), ReLU,
    Linear(3584 -> 3584), downsample 2) emits 12.5 adapter-frames/s in the
    Qwen2-7B embedding space (3584-d). Those features are spliced into the
    LLM input embeds at the <speech> token -- i.e. the adapter space IS the
    LLM token-embedding space.

  * CAR (Eq. 1-2) runs in this NATIVE space: E_s = L2-normalized adapter
    frames (valid frames only), E_h = L2-normalized Qwen2 `embed_tokens`
    rows of the hotword's subword token ids (bare encoding). tau=3 adapter
    frames = 240 ms per subword -- the paper's tau is in adapter units on
    its primary backbone, so it transfers directly (no recalibration).

  * HotwordModule (paper: inner dim 256, single-layer unidirectional LSTM
    bias encoder) operates at 256-d: trained input projections map adapter
    frames (acoustic context A) and hotword subword embeddings to 256;
    per-hotword LSTM over subwords -> H (K x 256);
    C = LayerNorm(H + HotWordAttn(H, A))                       (Eq. 3)
    g_t = AcousticAttn(q_proj(h_LLM_t), A)                      (Eq. 4)
    p_t = sigmoid(GateMLP(h_LLM_t (x) g_t))                     (Eq. 5)
    z_t = W_vocab(p_t * C_sum) + b_vocab,  C_sum = sum_k C_k    (Eq. 6)
    b_hotword = M ⊙ ReLU(z_t) with sparse mask M over the union of
    top-K hotword subword token ids.

  * h_LLM_t = Qwen2-7B last-layer hidden states. Training: teacher-forced
    forward over (prompt + speech + reference); the hidden state at merged
    position P + j + S - 2 predicts reference token j (P = prompt length,
    S = adapter frame count; derived from the released merge function's
    cumsum position math). Inference: forward hook on the Qwen2Model
    backbone, 1:1 aligned with logits-processor calls (counter diagnostics,
    mirroring the Whisper adaptation's verified approach).

  * Training (Eq. 7-8): dynamic character-span hotwords sampled from
    transcripts (1-2 contiguous spans, length 2-8 chars, hotword probability
    0.75, double-hotword probability 0.1); L_hw = dense CE of the raw
    (pre-mask/pre-ReLU) vocab projection at hotword-aligned token positions
    (retrieval-conditional: items whose true hotword misses CAR top-K
    contribute only L_gate); L_gate = token-level BCE(p_t, g_t) with
    g_t = 1 iff the token belongs to a hotword span; L = L_hw + 0.2 L_gate.
    Backbone ENTIRELY frozen (encoder + adapter + Qwen2 + released LoRA);
    only the HotwordModule trains.

  * Inference (Eq. 9): Z_asr^(i) = Z_ASR^(i) + alpha * b_hotword^(i),
    alpha = 0.4, K = 5, tau = 3, greedy decode, frozen backbone.

Deviations from the paper (honest flags; all documented here because the
task constrains edits to experiments/ + tests):
  1. TRAINING DATA: paper = AISHELL-1 + KeSpeech (~1720 h). KeSpeech is not
     obtainable from this server (official distribution = Baidu Pan behind a
     usage agreement; every Hugging Face mirror carries test-split only;
     modelscope.cn unreachable). Fallback: AISHELL-1 TRAIN split only
     (~150 h, 120,418 utts) -- reported as a training-scale deviation.
  2. K-aggregation in Eq. 6: paper's W_vocab(p_t * C) is ambiguous for
     K > 1 hotwords; implemented as C_sum = sum_k C_k with a single union
     sparse mask (literal single-W_vocab/single-M reading), identical to the
     Whisper adaptation's documented choice -- L_hw supervises exactly the
     same summed quantity that inference adds.
  3. LSTM interpretation: per-hotword unidirectional LSTM over its subword
     sequence, final hidden = contextualized hotword vector (K x d), per
     the paper's "K x d hotword embeddings H".
  4. Module input projections (3584 -> 256 for A and hotword embeddings,
     3584 -> 256 query projection for h_LLM_t) are part of the TRAINED
     module; the paper states "inner dim 256" without specifying where the
     adapter-space -> inner-dim mapping happens.
  5. Training distractors: dynamic character spans sampled from other
     training transcripts (paper: dynamic construction "to avoid manual
     labeling"; distractor source unspecified).
  6. bfloat16 backbone inference (paper precision unspecified); CAR/module
     math in float32.
  7. Paper's Financial/Medical sets are Qifu-internal (not obtainable);
     public comparison points = SeACo Aishell1-NE (already in-repo) + our
     AISHELL-1 zh harness.

Superseded reference (mechanism structure, NOT backbone): the Whisper
adaptation experiments/afgbias_whisper.py is kept in-repo as a documented
deviation; this file is the faithful baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------
# Dimensions (FireRedASR-LLM-L + Qwen2-7B-Instruct, verified from source)
# --------------------------------------------------------------------------
ADAPTER_DIM = 3584          # Qwen2-7B hidden size = adapter output dim
D_MODEL = 256               # paper: HotwordModule inner dim
FBANK_FPS = 100.0           # kaldi fbank, frame_shift=10 ms
ENC_SUBSAMPLE = 4           # ConformerEncoder Conv2dSubsampling (stride 2x2)
ADAPTER_DS = 2              # released encoder_downsample_rate
ADAPTER_FPS = FBANK_FPS / ENC_SUBSAMPLE / ADAPTER_DS   # 12.5 frames/s
LLM_DIM = ADAPTER_DIM       # h_LLM_t dim (Qwen2 last hidden)

DEFAULT_SPEECH_TOKEN = "<speech>"
# Decode-mode chat template rendered (LlmTokenizerWrapper.preprocess_texts,
# decode=True): assistant content empty, no trailing <im_end>.
PROMPT_STR = ("<|im_start|>user\n" + DEFAULT_SPEECH_TOKEN +
              "请转写音频为文字" + "<|im_end|>\n" +
              "<|im_start|>assistant\n")


def l2n(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Row-wise L2 normalization (paper: 'normalized' features/embeddings)."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


@dataclass
class AfgFRConfig:
    """Hyperparameters for the faithful FireRedASR AFG-Bias reproduction.

    Paper-fixed values (Interspeech 2026 wu26i §2.4-2.5, §3.1): inner dim
    256, single-layer unidirectional LSTM, tau=3, K=5, alpha=0.4,
    lambda_gate=0.2, span length 2-8 chars, hotword prob 0.75, double
    hotword prob 0.1. Schedule hyperparameters (lr/epochs/batch) are not
    specified in the paper; defaults mirror the superseded Whisper
    adaptation's documented schedule.
    """

    d_model: int = D_MODEL
    n_heads: int = 4
    top_k: int = 5
    tau: int = 3                 # adapter frames (80 ms each) -- paper value
    alpha: float = 0.4           # paper value
    lambda_gate: float = 0.2     # paper value
    hw_prob: float = 0.75        # paper: dynamic hotword sampling prob
    double_prob: float = 0.1     # paper: double-hotword prob
    span_min: int = 2            # paper: span length 2-8 chars
    span_max: int = 8
    n_distractors_train: int = 19
    module_lr: float = 5e-4
    module_epochs: int = 6
    module_batch: int = 16
    seed: int = 20261224


# --------------------------------------------------------------------------
# CAR scoring (paper Eq. 1-2), vectorized over candidates.
# Mechanism-identical to the tested implementation in afgbias_whisper.py
# (dimension-agnostic); kept here so the faithful baseline is standalone.
# --------------------------------------------------------------------------

def car_scores(a: torch.Tensor, cand_embs: torch.Tensor,
               cand_lens: torch.Tensor, tau: int) -> torch.Tensor:
    """AFG-Bias CAR scores (Eq. 1-2) for one utterance.

    S_i(p) = max_{0<=k<tau} cos(E_s[p + i*tau + k], E_h[i]);
    score(w) = (1/L) * sum_i max_p S_i(p), p over valid offsets.

    Args:
        a: (T, d) L2-normalized adapter frames (valid only).
        cand_embs: (N, Lmax, d) L2-normalized subword embeddings (padded).
        cand_lens: (N,) long subword counts (>= 1).
        tau: Per-subword receptive field in adapter frames. If T < Lmax*tau
            the window rescales (tau_eff = max(1, T // Lmax)) so every
            candidate window fits (degenerate-audio fallback).

    Returns:
        (N,) float scores.
    """
    t = a.shape[0]
    n, lmax = cand_embs.shape[0], cand_embs.shape[1]
    if n == 0:
        return torch.zeros(0, device=a.device)
    tau_eff = min(tau, max(1, t // max(1, lmax)))
    if t <= tau_eff:
        sim = a @ cand_embs.reshape(n * lmax, -1).t()
        sim = sim.reshape(t, n, lmax)
        m = sim.max(dim=0).values
        mask = (torch.arange(lmax, device=a.device)[None, :] <
                cand_lens[:, None])
        return (m * mask).sum(dim=1) / cand_lens.clamp_min(1).float()
    sim = torch.einsum("td,nld->tnl", a, cand_embs)
    pooled = sim.unfold(0, tau_eff, 1).max(dim=-1).values
    scores = torch.zeros(n, device=a.device)
    p_max = t - tau_eff
    for l in range(lmax):
        lo = l * tau_eff
        q = p_max - lo + 1
        if q <= 0:
            continue
        seg = pooled[lo:lo + q, :, l]
        p_lim = (t - cand_lens * tau_eff).clamp_min(0)
        p_grid = torch.arange(q, device=a.device)
        valid = (p_grid[:, None] <= p_lim[None, :]) & (cand_lens[None, :] > l)
        seg = seg.masked_fill(~valid, float("-inf"))
        m_l = seg.max(dim=0).values
        scores = scores + torch.where(torch.isfinite(m_l), m_l,
                                      torch.zeros_like(m_l))
    return scores / cand_lens.clamp_min(1).float()


# --------------------------------------------------------------------------
# Text side: Qwen2 subword embeddings (frozen backbone) for CAR + module
# --------------------------------------------------------------------------

def word_subword_ids(tokenizer, word: str) -> list[int]:
    """Bare-encoding subword token ids for a hotword (CAR text side)."""
    return [int(i) for i in tokenizer(word, add_special_tokens=False)["input_ids"]]


class QwenTextIndex:
    """Caches L2-normalized Qwen2 embedding rows for a fixed word pool.

    The shared space is the NATIVE adapter space: embed_tokens rows live in
    the same 3584-d space the adapter projects into (they are consumed as
    LLM input embeds), so cosine(E_s, E_h) is meaningful without training.

    Args:
        embed_tokens: Frozen Qwen2 input embedding table (V, 3584).
        tokenizer: FireRedASR LLM tokenizer wrapper.
        device: Compute device.
    """

    def __init__(self, embed_tokens, tokenizer,
                 device: torch.device):
        # accepts the nn.Embedding module or its .weight Parameter
        self.embed = (embed_tokens if isinstance(embed_tokens, nn.Module)
                      else nn.Embedding.from_pretrained(embed_tokens,
                                                        freeze=True))
        self.tok = tokenizer
        self.device = device
        self._cache: dict[str, torch.Tensor] = {}
        self._ids: dict[str, list[int]] = {}

    def ids(self, word: str) -> list[int]:
        if word not in self._ids:
            self._ids[word] = word_subword_ids(self.tok, word)
        return self._ids[word]

    def get(self, word: str) -> torch.Tensor | None:
        """(L, 3584) L2-normalized subword embeddings, or None if empty."""
        if word in self._cache:
            return self._cache[word]
        ids = self.ids(word)
        if not ids:
            return None
        with torch.no_grad():
            rows = self.embed(torch.tensor(ids, device=self.device))
            emb = l2n(rows.float())
        self._cache[word] = emb.cpu()
        return emb

    def batch(self, words: Sequence[str]
              ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad a word batch into (N, Lmax, 3584) L2-normed embs + (N,) lens."""
        embs, lens = [], []
        for w in words:
            e = self.get(w)
            if e is None:
                e = torch.zeros(1, ADAPTER_DIM)
            embs.append(e)
            lens.append(len(self.ids(w)) or 1)
        if not words:
            return (torch.zeros(0, 1, ADAPTER_DIM),
                    torch.zeros(0, dtype=torch.long))
        lmax = max(e.shape[0] for e in embs)
        out = torch.zeros(len(words), lmax, ADAPTER_DIM)
        for i, e in enumerate(embs):
            out[i, : e.shape[0]] = e
        return out.to(self.device), torch.tensor(lens, device=self.device)


# --------------------------------------------------------------------------
# HotwordBiasModule (paper §2.3, inner dim 256) -- the ONLY trained part
# --------------------------------------------------------------------------

class HotwordBiasModuleFR(nn.Module):
    """AFG-Bias HotwordModule on FireRedASR (paper §2.3-2.4, inner 256).

    Forward pieces (used separately by training and inference):
      * encode_hotwords: project subword embeddings 3584->256, per-hotword
        unidirectional LSTM -> contextualized H (K x 256).
      * enhance: C = LayerNorm(H + HotWordAttn(H, A))          (Eq. 3)
      * gate: g_t = AcousticAttn(q_proj(h_t), A);
              p_t = sigmoid(GateMLP(h_t (x) g_t))              (Eq. 4-5)
      * bias_logits: z = W_vocab(p_t * C_sum) + b_vocab,
              C_sum = sum_k C_k                                (Eq. 6)
    """

    def __init__(self, cfg: AfgFRConfig, vocab_size: int):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.text_proj = nn.Linear(ADAPTER_DIM, d)   # E_h -> inner
        self.ac_proj = nn.Linear(ADAPTER_DIM, d)     # adapter frames -> A
        self.lstm = nn.LSTM(d, d, num_layers=1, batch_first=True)
        self.ln_c = nn.LayerNorm(d)
        self.hw_attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.q_proj = nn.Linear(LLM_DIM, d)          # h_LLM_t query proj
        self.ac_attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.gate_mlp = nn.Sequential(
            nn.Linear(LLM_DIM + d, d), nn.ReLU(), nn.Linear(d, 1)
        )
        self.w_vocab = nn.Linear(d, vocab_size, bias=False)
        self.b_vocab = nn.Parameter(torch.zeros(vocab_size))

    def project_acoustic(self, a: torch.Tensor) -> torch.Tensor:
        """A = l2n(ac_proj(adapter frames)); (..., 3584) -> (..., 256)."""
        return l2n(self.ac_proj(a.float()))

    def encode_hotwords(self, sub_embs: torch.Tensor,
                        sub_lens: torch.Tensor) -> torch.Tensor:
        """Per-hotword LSTM over subword sequences -> H (B, K, 256).

        Args:
            sub_embs: (B, K, Lmax, 3584) L2-normalized subword embeddings
                (zero-padded; causal LSTM makes padding past L-1 inert).
            sub_lens: (B, K) long subword counts.
        """
        b, k, lmax, _ = sub_embs.shape
        flat = self.text_proj(sub_embs.float()).reshape(b * k, lmax, -1)
        out, _ = self.lstm(flat)
        idx = (sub_lens.reshape(b * k,) - 1).clamp_min(0)
        gathered = out[torch.arange(b * k, device=out.device), idx]
        return gathered.reshape(b, k, -1)

    def enhance(self, h: torch.Tensor, a_pad: torch.Tensor,
                a_mask: torch.Tensor) -> torch.Tensor:
        """C = LayerNorm(H + HotWordAttn(H, A)) (Eq. 3). (B,K,256)."""
        attn_out, _ = self.hw_attn(h, a_pad, a_pad, key_padding_mask=a_mask)
        return self.ln_c(h + attn_out)

    def gate(self, h_llm: torch.Tensor, a_pad: torch.Tensor,
             a_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Acoustic-attention + gate (Eq. 4-5).

        Args:
            h_llm: (B, Tq, 3584) LLM hidden states (queries).
            a_pad: (B, T, 256) projected acoustic contexts.
            a_mask: (B, T) bool, True = padding.

        Returns:
            (g (B, Tq, 256), p (B, Tq, 1) sigmoid gate values).
        """
        h_llm = h_llm.float()
        q = self.q_proj(h_llm)
        g, _ = self.ac_attn(q, a_pad, a_pad, key_padding_mask=a_mask)
        p = torch.sigmoid(self.gate_mlp(torch.cat([h_llm, g], dim=-1)))
        return g, p

    def bias_logits(self, p: torch.Tensor, c_sum: torch.Tensor) -> torch.Tensor:
        """Raw vocabulary projection z = W_vocab(p * C_sum) + b_vocab.

        Args:
            p: (B, Tq, 1) gate values.
            c_sum: (B, 256) summed enhanced hotword features.

        Returns:
            (B, Tq, V) raw (pre-mask, pre-ReLU) bias logits.
        """
        return self.w_vocab(p * c_sum.unsqueeze(1)) + self.b_vocab


# --------------------------------------------------------------------------
# Dynamic hotword construction (paper §2.4)
# --------------------------------------------------------------------------

# Exact mirrors of LlmTokenizerWrapper.clean_text (FireRedASR source):
# punctuation class + CJK split pattern WITH capture group (the capture is
# what keeps CJK chars in re.split output).
_PUNCT_RE = re.compile("[\uff0c\u3002\uff1f\uff01,\\.!?《》（）\u00b7\u201c\u201d\u3001\\\\/]")
_CJK_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff])")


def clean_ref_text(text: str) -> str:
    """FireRedASR clean_text equivalent: drop punc, merge/remove spaces
    around CJK, lowercase (mirrors LlmTokenizerWrapper.clean_text)."""
    t = _PUNCT_RE.sub("", text)
    t = re.sub(r"\s+", " ", t)
    parts = [p for p in _CJK_RE.split(t.strip()) if p.strip()]
    t = "".join(parts).strip().lower()
    return t


def _overlaps(a: range, b: range) -> bool:
    """True when two integer ranges share at least one index."""
    return max(a.start, b.start) < min(a.stop, b.stop)


def sample_hotword_spans(chars: list[str], rng: random.Random,
                         cfg: AfgFRConfig) -> list[tuple[int, int]]:
    """Dynamic character-span hotwords from one transcript (paper §2.4).

    1-2 contiguous spans, length 2-8 chars; a hotword is sampled with prob
    cfg.hw_prob (0.75), and the second (double) hotword with prob
    cfg.double_prob (0.1) conditional on the first. Spans are disjoint.

    Args:
        chars: cleaned transcript as a character list.
        rng: seeded Random (per item per epoch -> dynamic across epochs).
        cfg: AfgFRConfig.

    Returns:
        List of (start, end) char spans (possibly empty).
    """
    n = len(chars)
    if n < cfg.span_min or rng.random() >= cfg.hw_prob:
        return []
    spans: list[tuple[int, int]] = []
    used: list[range] = []

    def _draw() -> tuple[int, int] | None:
        lo_len = cfg.span_min
        hi_len = min(cfg.span_max, n)
        if hi_len < lo_len:
            return None
        for _ in range(24):
            ln = rng.randint(lo_len, hi_len)
            s = rng.randint(0, n - ln)
            r = range(s, s + ln)
            if not any(_overlaps(r, u) for u in used):
                return (s, s + ln)
        return None

    first = _draw()
    if first is None:
        return []
    spans.append(first)
    used.append(range(*first))
    if rng.random() < cfg.double_prob:
        second = _draw()
        if second is not None:
            spans.append(second)
            used.append(range(*second))
    return spans


def span_token_positions(offsets: list[tuple[int, int]],
                         spans: list[tuple[int, int]]) -> list[int]:
    """Token positions whose char span intersects any hotword span.

    Overlap rule (identical to the Whisper adaptation's tokenize_reference):
    a token is hotword-aligned when its char span [s, e) intersects
    [hw_start, hw_end) for any sampled span.

    Args:
        offsets: tokenizer offset_mapping per token.
        spans: list of (start, end) char spans.

    Returns:
        Sorted list of aligned token indices.
    """
    pos: set[int] = set()
    for i, (s, e) in enumerate(offsets):
        if e <= s:  # special/empty token
            continue
        for hs, he in spans:
            if s < he and e > hs:
                pos.add(i)
                break
    return sorted(pos)


# --------------------------------------------------------------------------
# Backbone wrapper (frozen FireRedASR-LLM)
# --------------------------------------------------------------------------

def _zero_speech_padding(speech: torch.Tensor,
                         speech_lens: torch.Tensor) -> torch.Tensor:
    """Zero adapter output beyond each row's valid adapter-frame count (in place).

    The released ``FireRedAsrLlm._merge_input_ids_with_speech_features``
    hardcodes ``speech_lens = None`` (fireredasr_llm.py:160), discarding the
    per-row valid lengths. At batch>1 with variable-length utterances the
    padding adapter frames -- which the released ``Adapter`` does NOT mask
    (it runs Linear->ReLU->Linear over encoder-zeroed pad frames, emitting a
    bias-driven constant vector) -- are therefore spliced into the LLM input
    AND marked attended (``final_attention_mask |= speech_to_overwrite``),
    corrupting free-running decoding. The defect is latent at the released
    default ``batch_size=1`` (no padding exists) but fires in our batched eval
    (SeACo/AISHELL lengths 2.1-14.7 s; probe 2026-12-26 confirmed pad slots
    ``[k+len_i, k+S_max)`` attended with garbage embeddings). Zeroing the pad
    frames makes their (still-attended) contribution negligible against real
    keys. The EN/Whisper track is unaffected: HF ``generate`` masks padding.

    No-op when every row is already full length (batch==1 / equal lengths).
    """
    s_max = speech.shape[1]
    for i in range(speech.shape[0]):
        n = int(speech_lens[i].item())
        if n < s_max:
            speech[i, n:] = 0.0
    return speech


class FireRedBackbone:
    """Frozen FireRedASR-LLM backbone + frozen feature extractor.

    Everything (conformer encoder, released Adapter, Qwen2-7B, released
    LoRA) is frozen per the paper ("all backbone LLMs remain entirely
    frozen"); only the HotwordBiasModuleFR trains.

    Args:
        model_dir: FireRedASR-LLM-L directory (contains Qwen2-7B-Instruct
            symlink, asr_encoder.pth.tar, model.pth.tar, cmvn.ark).
        device: compute device.
        dtype: backbone compute dtype (bf16 default; paper unspecified).
    """

    def __init__(self, model_dir: str | Path, device: torch.device,
                 dtype: torch.dtype = torch.bfloat16):
        import sys
        src = Path("/tmp/FireRedASR")
        if src.exists() and str(src) not in sys.path:
            sys.path.insert(0, str(src))
        torch.serialization.add_safe_globals([argparse.Namespace])
        from fireredasr.models.fireredasr import (
            FireRedAsr, load_firered_llm_model_and_tokenizer)

        self.model_dir = str(model_dir)
        self.device = device
        self.dtype = dtype
        model, tokenizer = load_firered_llm_model_and_tokenizer(
            str(Path(model_dir) / "model.pth.tar"),
            str(Path(model_dir) / "asr_encoder.pth.tar"),
            str(Path(model_dir) / "Qwen2-7B-Instruct"),
        )
        model = model.to(device=device, dtype=dtype)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.tokenizer = tokenizer
        from fireredasr.data.asr_feat import ASRFeatExtractor
        self.feat = ASRFeatExtractor(str(Path(model_dir) / "cmvn.ark"))
        self.vocab_size = int(len(tokenizer))
        prompt_ids = tokenizer(PROMPT_STR, add_special_tokens=False)["input_ids"]
        self.prompt_ids = [int(i) for i in prompt_ids]
        assert DEFAULT_SPEECH_TOKEN in tokenizer.convert_ids_to_tokens(
            self.prompt_ids), "<speech> token missing from prompt"
        # Hook target: Qwen2Model backbone inside the peft-wrapped LLM.
        self._llm_inner = model.llm.base_model.model.model

    # -- features -----------------------------------------------------------

    def fbank(self, wavs: Sequence[np.ndarray]):
        """(feats, lengths, durs) via the released ASRFeatExtractor."""
        paths = []
        tmpdir = Path("/tmp/afgb_fr_wav")
        tmpdir.mkdir(exist_ok=True)
        for i, w in enumerate(wavs):
            import soundfile as sf
            p = tmpdir / f"w{i}.wav"
            sf.write(p, np.asarray(w, dtype=np.float32), 16000)
            paths.append(str(p))
        return self.feat(paths)

    def fbank_waves(self, waves: Sequence[np.ndarray]):
        """In-memory fbank+CMVN via the released extractor's internals.

        IMPORTANT: the released ASRFeatExtractor feeds kaldiio.load_mat
        output (raw int16 PCM samples) to KaldifeatFbank -- NOT
        float-normalized audio. Waveforms here are float32 in [-1, 1];
        rescale by 32768 to reproduce the released convention exactly
        (verified bit-identical: feat diff 0.0 vs the path-based call).

        Args:
            waves: 1-D float32 waveforms at 16 kHz.

        Returns:
            (feats_pad, lengths, durs) exactly as ASRFeatExtractor.__call__.
        """
        feats = []
        durs = []
        for w in waves:
            w16 = np.round(np.asarray(w, dtype=np.float64)
                           * 32768.0).astype(np.int16)
            f = self.feat.fbank((16000, w16))
            if self.feat.cmvn is not None:
                f = self.feat.cmvn(f)
            feats.append(torch.from_numpy(np.asarray(f)).float())
            durs.append(float(np.asarray(w).size) / 16000.0)
        lengths = torch.tensor([f.size(0) for f in feats]).long()
        return self.feat.pad_feat(feats, 0.0), lengths, durs

    @torch.no_grad()
    def adapter_frames(self, feats: torch.Tensor,
                       lengths: torch.Tensor) -> list[torch.Tensor]:
        """Encoder+adapter -> per-utterance valid E_s (T_i, 3584) fp32.

        Valid frames = first speech_lens[i] adapter frames (padding frames
        carry no speech and would corrupt the sliding-window max).
        """
        feats = feats.to(device=self.device, dtype=self.dtype)
        lengths = lengths.to(self.device)
        enc_outs, enc_lengths, _ = self.model.encoder(feats, lengths)
        speech, speech_lens = self.model.encoder_projector(enc_outs,
                                                           enc_lengths)
        out = []
        for i in range(speech.shape[0]):
            n = int(speech_lens[i].item())
            out.append(speech[i, :n].float().cpu())
        return out

    @torch.no_grad()
    def teacher_force_hidden(self, es_row: torch.Tensor,
                             ref_ids: list[int]) -> torch.Tensor:
        """Teacher-forced Qwen2 hidden states at reference-predicting slots.

        Runs the frozen LLM over (prompt + speech features + reference
        tokens) and returns h (R, 3584) where h[j] is the hidden state
        predicting reference token j -- merged position P + j + S - 2
        (derived from the released merge function's cumsum position math;
        the server smoke test verifies it empirically via lm_head/logit
        consistency). Captured with the SAME forward hook used at
        inference, so training and inference h_LLM_t come from one source.

        Args:
            es_row: (S, 3584) fp32 adapter frames (single utterance).
            ref_ids: reference token ids (cleaned transcript).

        Returns:
            (R, 3584) fp32 CPU hidden states.
        """
        m = self.model
        s = es_row.shape[0]
        speech = es_row.to(device=self.device, dtype=self.dtype).unsqueeze(0)
        input_ids = torch.tensor([self.prompt_ids + ref_ids],
                                 device=self.device)
        attention_mask = torch.ones_like(input_ids)
        embeds = m.llm.get_input_embeddings()(input_ids)
        merged, amask, _ = m._merge_input_ids_with_speech_features(
            speech, embeds, input_ids, attention_mask,
            speech_lens=torch.tensor([s], device=self.device))
        capture_full: dict = {}

        def _hook(module, args, output):
            hs = output.last_hidden_state if hasattr(
                output, "last_hidden_state") else output[0]
            capture_full["h"] = hs[0].float().cpu()

        handle = self._llm_inner.register_forward_hook(_hook)
        try:
            m.llm(inputs_embeds=merged, attention_mask=amask,
                  use_cache=False)
        finally:
            handle.remove()
        # Same hook source as inference (LLMHiddenCapture) so the gate sees
        # one consistent h_LLM_t definition; position formula below verified
        # empirically by the smoke stage (lm_head top-1 agreement).
        hidden = capture_full["h"]  # (P+S+R-1, 3584)
        p = len(self.prompt_ids)
        idx = [p + j + s - 2 for j in range(len(ref_ids))]
        idx = [max(0, min(i, hidden.shape[0] - 1)) for i in idx]
        return hidden[torch.tensor(idx)]

    @torch.no_grad()
    def generate(self, feats: torch.Tensor, lengths: torch.Tensor,
                 logits_processor: list | None = None,
                 max_new_tokens: int = 0,
                 repetition_penalty: float = 1.0) -> torch.Tensor:
        """Greedy decode mirroring FireRedAsrLlm.transcribe + bias hook.

        Args:
            repetition_penalty: decode ablation knob (default 1.0 = library
                default / our paper-faithful setting; the official FireRedASR
                example uses 3.0 -- tested in the 2026-12-26 CER A/B).
        """
        m = self.model
        feats = feats.to(device=self.device, dtype=self.dtype)
        lengths = lengths.to(self.device)
        enc_outs, enc_lengths, _ = m.encoder(feats, lengths)
        speech, speech_lens = m.encoder_projector(enc_outs, enc_lengths)
        # The released merge ignores speech_lens (hardcoded None) and attends
        # to pad speech frames at batch>1; zero them so they carry no spurious
        # signal (see _zero_speech_padding). No-op at batch==1 / equal lengths.
        _zero_speech_padding(speech, speech_lens)
        input_ids = torch.tensor([self.prompt_ids] * feats.shape[0],
                                 device=self.device)
        attention_mask = torch.ones_like(input_ids)
        embeds = m.llm.get_input_embeddings()(input_ids)
        merged, amask, _ = m._merge_input_ids_with_speech_features(
            speech.to(embeds.dtype), embeds, input_ids, attention_mask,
            speech_lens=speech_lens)
        cap = max_new_tokens if max_new_tokens > 0 else speech.shape[1]
        gen = m.llm.generate(
            inputs_embeds=merged, max_new_tokens=cap, num_beams=1,
            do_sample=False, min_length=0, top_p=1.0,
            repetition_penalty=repetition_penalty,
            length_penalty=1.0, temperature=1.0,
            bos_token_id=m.llm.config.bos_token_id,
            eos_token_id=m.llm.config.eos_token_id,
            pad_token_id=m.llm.config.pad_token_id,
            logits_processor=logits_processor,
        )
        return gen


class LLMHiddenCapture:
    """Captures Qwen2 last-hidden states via forward hook (1 step = 1 call).

    Mirrors the Whisper adaptation's DecoderHiddenCapture: prefill capture
    is (B, L, 3584) -> last row; subsequent cached steps are (B, 1, 3584).
    Hook calls align 1:1 with logits-processor calls under greedy decode
    (counter diagnostics recorded by the caller).
    """

    def __init__(self, inner_model: nn.Module):
        self.latest: torch.Tensor | None = None
        self.n_calls = 0
        self._handle = inner_model.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        hs = output.last_hidden_state if hasattr(output, "last_hidden_state") \
            else output[0]
        self.latest = hs[:, -1, :]
        self.n_calls += 1

    def remove(self):
        self._handle.remove()


class AfgFRBiasProcessor:
    """Logits processor adding the AFG learned bias (Eq. 9).

    scores += alpha * M ⊙ ReLU(W_vocab(p_t * C_sum) + b_vocab)

    Args:
        capture: LLMHiddenCapture (reads the current step's h_LLM_t).
        module: trained HotwordBiasModuleFR (frozen).
        a_pad: (B, T, 256) projected acoustic contexts.
        a_mask: (B, T) bool padding mask.
        c_sum: (B, 256) summed enhanced hotword features.
        mask_dense: (B, V) float 0/1 sparse mask (union of top-K ids).
        alpha: fusion scale (paper: 0.4).
    """

    def __init__(self, capture: LLMHiddenCapture, module: HotwordBiasModuleFR,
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
        self.n_calls += 1
        h = self.capture.latest
        if h is None or h.shape[0] != scores.shape[0]:
            return scores
        with torch.no_grad():
            _, p = self.module.gate(h.unsqueeze(1), self.a_pad, self.a_mask)
            z = self.module.bias_logits(p, self.c_sum)[:, 0, :]
            bias = torch.relu(z) * self.mask
            if bias.shape[-1] < scores.shape[-1]:
                # Qwen2 LM head emits padded-vocab width (e.g. 152064) while
                # bias/mask are built at len(tokenizer) (e.g. 151647): zero-pad
                # so padding ids (never hotwords) get no boost -- mathematically
                # neutral for real tokens. Fixes the dim-1 RuntimeError in eval
                # generate() (2026-12-26, zh track, seaco-dev afg arm).
                bias = torch.nn.functional.pad(
                    bias, (0, scores.shape[-1] - bias.shape[-1]))
            out = scores.float() + self.alpha * bias
        return out.to(scores.dtype)


def build_item_state(module: HotwordBiasModuleFR, a: torch.Tensor,
                     topk_words: list[str], tix: QwenTextIndex,
                     device: torch.device) -> dict:
    """Precompute per-item inference state (A, C_sum, sparse mask ids).

    Args:
        module: trained HotwordBiasModuleFR (frozen).
        a: (T, 3584) fp32 adapter frames (valid).
        topk_words: CAR top-K words for this item.
        tix: QwenTextIndex.
        device: compute device.

    Returns:
        {"a256": (T,256) projected ctx, "c_sum": (256,), "mask_ids": ids}.
    """
    with torch.no_grad():
        a256 = module.project_acoustic(a.to(device)).cpu()
        if topk_words:
            embs, lens = tix.batch(topk_words)
            H = module.encode_hotwords(embs.unsqueeze(0), lens.unsqueeze(0))
            C = module.enhance(H, a256.unsqueeze(0).to(device),
                               torch.zeros(1, a256.shape[0], dtype=torch.bool,
                                           device=device))
            c_sum = C.sum(dim=1)[0].cpu()
        else:
            c_sum = torch.zeros(D_MODEL)
        ids: list[int] = []
        for w in topk_words:
            ids.extend(tix.ids(w))
    return {"a256": a256, "c_sum": c_sum, "mask_ids": sorted(set(ids))}


def collate_states(states: list[dict], vocab_size: int,
                   device: torch.device) -> dict:
    """Pad item states into processor tensors (B, T, 256) / (B, V)."""
    b = len(states)
    tmax = max(s["a256"].shape[0] for s in states)
    a_pad = torch.zeros(b, tmax, D_MODEL, device=device)
    a_mask = torch.ones(b, tmax, dtype=torch.bool, device=device)
    c_sum = torch.zeros(b, D_MODEL, device=device)
    mask = torch.zeros(b, vocab_size, device=device)
    for r, s in enumerate(states):
        a = s["a256"].to(device)
        a_pad[r, : a.shape[0]] = a
        a_mask[r, : a.shape[0]] = False
        c_sum[r] = s["c_sum"].to(device)
        if s["mask_ids"]:
            mask[r, torch.tensor(s["mask_ids"], device=device)] = 1.0
    return {"a_pad": a_pad, "a_mask": a_mask, "c_sum": c_sum, "mask": mask}


# --------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------

def save_checkpoint(path: Path, cfg: AfgFRConfig,
                    module: HotwordBiasModuleFR, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(cfg), "module": module.state_dict(),
                "meta": meta}, path)


def load_checkpoint(path: Path, vocab_size: int,
                    device: torch.device) -> tuple[AfgFRConfig,
                                                   HotwordBiasModuleFR, dict]:
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = AfgFRConfig(**blob["cfg"])
    module = HotwordBiasModuleFR(cfg, vocab_size).to(device)
    module.load_state_dict(blob["module"])
    for p in module.parameters():
        p.requires_grad_(False)
    module.eval()
    return cfg, module, blob.get("meta", {})