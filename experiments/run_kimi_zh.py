"""WS-B ZH runner: JEPA/CAR gate arms + always_boost + no_gate on the
Kimi-Audio-7B frozen backbone (basis ``kimi-zh-v1`` /
``kimi-instruct-zh-v1``).

FINAL BOUNDARY RESULT (2026-12-27, docs/WSB_KIMI_NOTES.md §10): NEITHER
Kimi variant transcribes the ZH harness in this environment. BASE-7B is
degenerate even on the repaired stack (pretrained, not SFT for
instruction ASR). Instruct (parent-approved switch) passes every
mechanism gate -- injection neutrality bit-identical on real weights,
tokenizer 2500/2500, gate delegation, smoke PASS -- grounds chat-mode
audio coherently, and transcribes its own demo clip; but ASR-
instruction mode degenerates (七-attractor) on raw AISHELL, harness
audio and repo QA audio under BOTH the infer.py protocol AND the
official evalkit protocol (rep-penalty 1.1), across instruction
variants, gains and lengths. Stream ablation shows partial grounding
(codes-only enumerates the reference's actual opening 一二); static
verification is exhaustive and clean (weights 419/419, rope ==
checkpoint formula, glm4 mel v5 == vendor-pinned 4.44.1, eager == SDPA
stub). Per the honest gate: reported, NOT forced; the full e2e was
deliberately not run. MODEL_DIR/BASIS_ID are env-driven
(``KIMI_MODEL_DIR``/``KIMI_BASIS_ID``; the variant is derived from the
checkpoint dir name and stamped into GEN_CONFIG + caches + results meta,
so caches of one variant can never mix with the other). Every layer
below is built, unit-tested, smoke-verified on real weights of both
variants, and CPU dry-run verified end-to-end -- ready to execute
unchanged should a future environment (official torch/flash-attn stack)
or checkpoint make Kimi viable.

Second frozen-backbone ATTEMPT of the WS-B versatility claim ("One
calibrated gate, N frozen backbones") after FireRedASR-LLM (basis
``firered-zh-v1``, ``run_wsb_zh_firered.py``) and OSUM (basis
``osum-zh-v1``) -- the pre-registered ≥2-new-backbone criterion is met
by those two; Kimi is documented in §10 as the boundary case. Arm
semantics, bias lists, gate scores and injection lists are the
run_v2_zh protocol VERBATIM -- only the decode backbone moves to
Kimi-Audio-7B, which is the whole point of the multi-backbone
workstream.

BACKBONE-AGNOSTIC GATE PROTOCOL (same audit as the FireRed runner):
the disc/CAR gate scores are hypothesis-free (waveform + bias-list +
frozen verifier + TTS CAR templates + g2p; no ASR text ever enters), so
this runner REUSES the Dec-23 score caches
(``v2_ws3_bilingual/cache/e2e_scores_zh_s*_n*__v2zh_*.json``) and the
cf4e191 rank-fallback thresholds (``run_v2_zh.compute_gate_thresholds_zh``)
unchanged: the gate decides WHICH words to inject from acoustics+text
only, and the Kimi backbone appears solely at the injection/decode step.
Reuse is exact, not a proxy.

B1.1 KIMI TOKENIZER ADAPTATION (the FireRed runner's Qwen2 subword path
does NOT transfer -- Kimi has its own tokenizer):
  * text side: Kimi BPE = ``TikTokenTokenizer`` (remote code in the
    checkpoint; tiktoken.model, 151643 base + 421 special = 152064 =
    ``kimia_token_offset`` = ``kimia_text_output_vocab``). Hotword words
    encode via ``tok.encode(word, bos=False, eos=False)``; the adaptation
    is verified by decode(encode(word)) == word round-trip (smoke + unit
    tests) and the boost hits the UNION of each word's ids (same union
    discipline as ``cbcb_arms.build_boost_matrix``).
  * audio side (input only, never boosted): GLM-4-Voice semantic codes
    (``THUDM/glm-4-voice-tokenizer``, +152064 offset) + bundled
    whisper-large-v3 continuous features. Loaded directory-style from
    ``~/models_hf/THUDM--glm-4-voice-tokenizer`` via a documented shim
    (upstream hardcodes the hub id).

INJECTION HOOK (no HF ``logits_processor`` in Kimi's decode path):
Kimi-Audio decodes through a CUSTOM dual-stream loop
(``kimia_infer.api.kimia.KimiAudio._generate_loop``) with a hand-rolled
``KimiASampler`` -- there is no HF generate()/logits_processor at all.
The equivalent hook: monkey-patch ``KimiASampler.sample_text_logits`` so
the ACTIVE boost vector (set via the ``text_boost()`` context manager,
module-global slot) is added to the text logits immediately before the
native sampler runs (before its repetition penalty / log_softmax /
argmax). Semantics == ``cbcb_arms.HotwordBoostProcessor`` (uniform
logits-domain boost over each item's injected-word ids). Neutrality:
boost None == native call untouched (bit-identical); an all-zero vector
is an exact float no-op (x + 0.0 == x), unit-tested. Empty injection
list -> NO boost vector for that utterance (native decode).

Decode basis (canonical, pinned): Kimi-Audio-7B BASE frozen, bf16,
greedy text decode (text_temperature 0.0, text_repetition_penalty 1.0
-- the official infer.py ASR values), **batch 1 pinned: the upstream
loop is single-stream by construction** (``.item()`` sampling, 4096-token
generation buffers), so the FireRed batch-composition sensitivity class
does not exist here; parallelism is across PROCESSES (--shard/--workers),
each config's cache file written by exactly one worker. max_new_tokens
capped at 4000 (upstream 7500-prompt_len overflows its own 4096 buffers
if a decode rambles; the cap turns a crash into a visible truncation --
documented deviation). Audio detokenizer (19GB TTS stack) NOT loaded --
ASR text output never touches it.

Evaluation runs at the SHARED zh_lang boundary
(``run_afgbias_firered._harness_metrics``: per-item recall/f1/precision +
macro cer + _count_subseq anti-FA vs the (seed,N) bias list + per_item
export + real pooled overall_cer) -- parity unit-tested against
``run_v2_zh.evaluate_block_zh`` exactly as the FireRed runner.

Stages (one process per stage; GPU1 only -- never touch GPU0; coordinate
with the OSUM agent via nvidia-smi before full runs):

  smoke   GPU sanity: tokenizer round-trip, unbiased decode non-empty,
          boosted decode non-empty + aligned, zero-boost neutrality,
          gate thresholds resolve (CPU part).
  prompts one-time GPU preprocessing: harness wavs -> native upstream
          prompt build (GLM-4 audio codes + whisper continuous features
          + chat template) -> provenance-stamped disk cache shared by
          all decode workers (arm-independent; built once).
  decode  seeds x N x arms: gate injection lists (CPU, from caches) ->
          cached batch-1 decodes (shard across --workers processes; each
          (arm,alpha,seed,n_tag,set) config written by one worker).
  eval    CPU-only: loads decode caches + recomputes injections ->
          shared-boundary eval -> kimi_zh_results_s{seed}__kimizh.json
          (per-seed, merge-safe, wsb_zh-compatible schema).
  analyze aggregate mean+-std over seeds -> kimi_zh_summary.{json,md}.

Usage (server):
    export PYTHONPATH=$HOME/wsb_kimi_deps
    CUDA_VISIBLE_DEVICES=1 ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_kimi_zh.py --stage smoke
    CUDA_VISIBLE_DEVICES=1 ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_kimi_zh.py --stage prompts
    for k in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=1 ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_kimi_zh.py --stage decode --shard $k --workers 4 &
    done
    ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_kimi_zh.py --stage eval && \
    ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_kimi_zh.py --stage analyze
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_afgbias_firered as R  # noqa: E402
import run_v2_core as V2C  # noqa: E402
import run_v2_zh as V2Z  # noqa: E402
import zh_lang  # noqa: E402
from common import DATA_DIR, OUT_DIR, log  # noqa: E402
from run_afgbias_firered import (TRAIN_SEEDS,  # noqa: E402
                                 build_bias_lists_zh_local, get_device,
                                 harness_items)

OUT_ROOT = OUT_DIR / "kimi_zh"
CACHE_DIR = OUT_ROOT / "cache"
WAV_DIR = OUT_ROOT / "wavs"
SEEDS_DEFAULT = list(TRAIN_SEEDS)
N_SWEEP_DEFAULT = (0, 100)
ARMS_DEFAULT = ("no_gate", "always_boost", "car_word_gate", "car_utt_gate",
                "jepa_utt_gate", "jepa_word_gate")
ALPHA_DEFAULT = 1.0     # primary boost magnitude (bare arm key). The alpha
                        # is a harness-side hyperparameter on Kimi text
                        # logits (same documented deviation class as the
                        # FireRed/CBCB runners: no per-backbone grid was
                        # run for the ZH track).
BATCH_DEFAULT = 1       # CANONICAL pin -- the upstream loop is
                        # single-stream; batch is part of the cache tag.
MODEL_DIR = Path(os.environ.get(
    "KIMI_MODEL_DIR",
    str(Path.home() / "models_hf" / "moonshotai--Kimi-Audio-7B")))
# Model variant derived from the checkpoint directory name -- stamped into
# GEN_CONFIG (decode-cache enforcement) + results meta + basis_id default.
# The BASE run (basis kimi-zh-v1) hit the transcription boundary (docs
# §10); the parent-approved Instruct run stamps kimi-instruct-zh-v1.
MODEL_VARIANT = ("Instruct" if MODEL_DIR.name.endswith("-Instruct")
                 else "BASE")
BASIS_ID = os.environ.get(
    "KIMI_BASIS_ID",
    "kimi-instruct-zh-v1" if MODEL_VARIANT == "Instruct" else "kimi-zh-v1")
REV = "rev1"
KIMI_REPO = Path(os.environ.get("KIMI_REPO",
                                str(Path.home() / "Kimi-Audio")))
GLM4_DIR = Path(os.environ.get(
    "KIMI_GLM4_DIR",
    str(Path.home() / "models_hf" / "THUDM--glm-4-voice-tokenizer")))
ASR_INSTRUCTION = "请将音频内容转换为文字。"   # official repo infer.py ASR prompt
FIXES_ERA = ("2026-12-27: kimi adapter v1 -- sampler-boost hook (no HF "
             "logits_processor upstream), prompt disk cache, directory-style "
             "load from ~/models_hf (parent infra), glm4 local-dir shim, "
             "4000-token generation cap (upstream 4096 buffer overflow "
             "guard)")
# Pinned generation config -- stamped into every decode cache + results
# meta; the cache loader enforces equality (provenance). The backbone
# string carries the model VARIANT: caches written under one variant must
# never be reused by the other (the loader's gen_config check catches it).
GEN_CONFIG = {
    "text_temperature": 0.0,          # greedy (official infer.py ASR value)
    "text_top_k": 5,                  # inert under greedy
    "text_repetition_penalty": 1.0,   # official infer.py ASR value
    "text_repetition_window_size": 16,
    "audio_temperature": 0.0,         # inert: audio tokens are blanked for
                                      # output_type="text"; pinned greedy
    "output_type": "text",
    "instruction": ASR_INSTRUCTION,
    "max_new_tokens_cap": 4000,       # deviation: upstream 7500-prompt_len
    "dtype": "bfloat16",
    "backbone": (f"moonshotai/Kimi-Audio-7B-{MODEL_VARIANT} "
                 f"(frozen; basis {BASIS_ID})"),
}
MAX_NEW_TOKENS_CAP = GEN_CONFIG["max_new_tokens_cap"]

# Fragment method mapping (scripts/unify_zh_numbers.py consumes these keys;
# identical to the FireRed WSB runner).
WSB_METHOD_MAP = {
    "car_word_gate": "car_style",
    "car_utt_gate": "car_utt_gate",
    "jepa_utt_gate": "jepa_utt",
    "jepa_word_gate": "jepa_word",
    "always_boost": "always_boost",
    "no_gate": "no_gate",
}


# ---------------------------------------------------------------------------
# gate protocol (run_v2_zh verbatim; backbone-agnostic -- see docstring)
# ---------------------------------------------------------------------------

def gate_ctx() -> dict:
    """Minimal ctx for :func:`run_v2_zh.compute_gate_thresholds_zh`.

    Verbatim copy of the FireRed WSB runner: the threshold resolver reads
    only ``ctx["tag"]`` and ``len(ctx["cal_items"])``; loaded from
    ``inserted_zh/pivot_cal.json`` (json only -- no waveforms, no models,
    no ASR).
    """
    cal_items = json.loads(
        (DATA_DIR / "inserted_zh" / "pivot_cal.json").read_text(
            encoding="utf-8"))
    return {"tag": "v2zh", "cal_items": cal_items}


def resolve_thresholds(ns: tuple = (0, 100)) -> dict:
    """Deployment thresholds -- DELEGATES to the cf4e191 resolver.

    Same function, same caches, same rank-fallback rule as the v2 track
    and the FireRed WSB runner (parity unit-tested).
    """
    return V2Z.compute_gate_thresholds_zh(gate_ctx(), V2Z.DEPLOY_FPR, ns=ns)


def load_e2e_scores(seed: int, n_bias: int, set_name: str) -> tuple:
    """Load the cached per-candidate (disc, car) gate-score rows.

    Cache-hit path of ``run_v2_zh.get_e2e_scores_zh`` verbatim. The scores
    are waveform+bias-list derived (verifier disc head / CAR templates) --
    backbone-agnostic, so the Dec-23 caches are valid inputs for a
    Kimi-basis run. FAILS LOUDLY when missing (recompute needs the
    verifier + TTS templates via ``run_v2_zh`` -- never silently rescore
    with different inputs).
    """
    path = (OUT_DIR / "v2_ws3_bilingual" / "cache" /
            f"e2e_scores_zh_s{seed}_n{n_bias}__v2zh_{set_name}.json")
    if not path.exists():
        raise FileNotFoundError(
            f"gate-score cache missing: {path} -- regenerate with "
            f"run_v2_zh --stage e2e (verifier+templates required); the "
            f"WS-B runner never rescores silently")
    blob = json.loads(path.read_text(encoding="utf-8"))
    return ([np.asarray(x) for x in blob["disc"]],
            [np.asarray(x) for x in blob["car"]])


def injections_for(arm: str, seed: int, n_bias: int, set_name: str,
                   thr: dict, items: list, vocab: dict) -> list:
    """Per-item injected word lists -- DELEGATES to run_v2_core.

    Verbatim copy of the FireRed WSB runner: ``run_v2_core.injection_lists``
    is the single implementation shared by the EN/ZH v2 runners; the glue
    runner adds no gate logic of its own.
    """
    disc_rows, car_rows = load_e2e_scores(seed, n_bias, set_name)
    bias = build_bias_lists_zh_local(items, vocab, n_bias,
                                     seed=seed if set_name == "pos"
                                     else seed + 7919)
    k = min(len(disc_rows), len(bias))
    return V2C.injection_lists(arm, disc_rows[:k], car_rows[:k], bias[:k],
                               thr, n_bias)


# ---------------------------------------------------------------------------
# B1.1 Kimi tokenizer adaptation (hotword words -> Kimi BPE ids -> boost)
# ---------------------------------------------------------------------------

_WORD_IDS_CACHE: dict[str, list[int]] = {}


def kimi_word_ids(tokenizer, word: str) -> list[int]:
    """Bare-encoding Kimi BPE ids for a hotword.

    The Kimi analogue of ``afgbias_firered.word_subword_ids``: Kimi's text
    tokenizer is a tiktoken BPE (``TikTokenTokenizer`` remote code) whose
    encode API is ``encode(s, bos=False, eos=False)`` -- NOT the HF
    ``__call__(add_special_tokens=False)`` convention. Cache per process
    (the bias pool repeats across arms/seeds/N).
    """
    if word not in _WORD_IDS_CACHE:
        _WORD_IDS_CACHE[word] = [
            int(i) for i in tokenizer.encode(word, bos=False, eos=False)]
    return _WORD_IDS_CACHE[word]


def kimi_build_boost(tokenizer, bias_words_per_item: list[list[str]],
                     alpha: float, vocab_w: int):
    """Dense (B, vocab_w) float32 boost: ``alpha`` on each word's ids.

    Mirrors ``cbcb_arms.build_boost_matrix`` (uniform magnitude, union of
    ids per item) for the Kimi tokenizer. Ids outside [0, vocab_w) are
    dropped (defensive; hotword BPE ids are always < 151643 base vocab).
    """
    import torch
    bias = torch.zeros(len(bias_words_per_item), vocab_w,
                       dtype=torch.float32)
    for i, ws in enumerate(bias_words_per_item):
        ids = set()
        for w in ws:
            if w:
                ids.update(kimi_word_ids(tokenizer, w))
        ids = sorted(t for t in ids if 0 <= t < vocab_w)
        if ids:
            bias[i, torch.tensor(ids, dtype=torch.long)] = float(alpha)
    return bias


def apply_text_boost(logits, boost):
    """Add a (V,) boost vector to Kimi text logits.

    Accepts 2D (V,) or 3D (B, T, V) logits; the boost broadcasts over the
    time dim. Width mismatch zero-pads/trims the boost to the logits
    width -- the same padded-vocab discipline as
    ``cbcb_arms.HotwordBoostProcessor`` (a narrower boost is never
    silently dropped; padded ids are specials, never hotwords).
    Returns float32 (the native sampler log_softmax-es in float anyway;
    an all-zero boost is then an EXACT no-op: x + 0.0 == x).
    """
    import torch
    b = torch.as_tensor(boost)
    if logits.ndim == 3:
        b = b.unsqueeze(0).unsqueeze(0)   # (V,) -> (1, 1, V), broadcast T
    vb, vs = b.shape[-1], logits.shape[-1]
    if vb != vs:
        padded = torch.zeros((*b.shape[:-1], vs), dtype=b.dtype,
                             device=b.device)
        width = min(vb, vs)
        padded[..., :width] = b[..., :width]
        b = padded
    return logits + b.to(device=logits.device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# transformers-5 compat: the vendor TikTokenTokenizer (written for 4.44,
# never calls super().__init__) trips v5's __setattr__, which writes
# special-token attrs into self._special_tokens_map -- an instance attr
# that only PreTrainedTokenizerBase.__init__ creates. Direct
# instantiation with the map pre-set is behaviorally identical to the v4
# AutoTokenizer path for everything the inference uses (encode/decode/
# len/special_tokens/pad_id): the vendor __init__ HARDCODES all token
# config (bos/eos/unk/pad/specials from tiktoken.model) and ignores the
# tokenizer_config.json kwargs.
# ---------------------------------------------------------------------------

def load_kimi_text_tokenizer(model_dir):
    """Load the vendor TikTokenTokenizer directly (v5-compat)."""
    import importlib.util
    from pathlib import Path as _P
    model_dir = _P(str(model_dir))
    mod_path = model_dir / "tokenization_kimia.py"
    vocab = model_dir / "tiktoken.model"
    if not mod_path.exists() or not vocab.exists():
        raise FileNotFoundError(
            f"Kimi tokenizer files missing under {model_dir} "
            f"(need tokenization_kimia.py + tiktoken.model)")
    spec = importlib.util.spec_from_file_location(
        "kimi_tokenization_compat", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = mod.TikTokenTokenizer
    if not getattr(cls, "_wsb_v5_patched", False):
        orig_init = cls.__init__

        def _init(self, *a, **k):
            # v5 __setattr__ writes special-token attrs into
            # _special_tokens_map; the vendor __init__ never creates it
            object.__setattr__(self, "_special_tokens_map", {})
            orig_init(self, *a, **k)

        cls.__init__ = _init
        cls._wsb_v5_patched = True
    return cls(vocab_file=str(vocab))


class _CompatAutoTokenizer:
    """Stand-in for ``transformers.AutoTokenizer`` inside
    ``KimiAPromptManager`` (see load_kimi_text_tokenizer)."""

    @staticmethod
    def from_pretrained(model_path, *args, **kwargs):
        return load_kimi_text_tokenizer(model_path)


def install_tokenizer_compat_shim() -> None:
    """Point ``kimia_infer.api.prompt_manager.AutoTokenizer`` at the
    v5-compat facade (idempotent)."""
    import kimia_infer.api.prompt_manager as pmm
    pmm.AutoTokenizer = _CompatAutoTokenizer


# ---------------------------------------------------------------------------
# injection hook: the native sampler, boosted (no HF logits_processor
# exists in Kimi's custom decode loop)
# ---------------------------------------------------------------------------

def _bottom_right_causal_mask(tq: int, tk: int, device):
    """(Tq, Tk) bool attend-mask, bottom-right aligned (flash-attn >= 2.1
    causal semantics for q_len != kv_len; == the standard lower-triangular
    mask when tq == tk). True = attend."""
    import torch
    i = torch.arange(tq, device=device).unsqueeze(1)
    j = torch.arange(tk, device=device).unsqueeze(0)
    return j <= i + (tk - tq)


def _stub_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None,
                          causal=False, **kw):
    """SDPA equivalent of ``flash_attn.flash_attn_func``: (B, T, H, D)
    layout, exact softmax, bottom-right causal alignment, native GQA
    (k/v head counts divide q's -- repeat_interleave, flash grouping)."""
    import torch
    import torch.nn.functional as F
    hq = q.shape[2]          # (B, T, H, D) layout: heads = dim 2
    if k.shape[2] != hq:
        n_rep = hq // k.shape[2]
        k = k.repeat_interleave(n_rep, dim=2)
        v = v.repeat_interleave(n_rep, dim=2)
    mask = (_bottom_right_causal_mask(q.shape[1], k.shape[1], q.device)
            if causal else None)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        dropout_p=float(dropout_p or 0.0), scale=softmax_scale,
        attn_mask=mask)
    return out.transpose(1, 2)


def _stub_flash_attn_varlen_func(q, k, v, cu_seqlens_q=None,
                                 cu_seqlens_k=None, max_seqlen_q=None,
                                 max_seqlen_k=None, dropout_p=0.0,
                                 softmax_scale=None, causal=False, **kw):
    """SDPA equivalent of ``flash_attn.flash_attn_varlen_func``: packed
    (total, H, D) layout, per-segment exact-softmax causal attention,
    GQA repeat on the heads dim."""
    import torch
    import torch.nn.functional as F
    if k.shape[1] != q.shape[1]:
        n_rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
    cu_q = [int(x) for x in cu_seqlens_q.tolist()]
    cu_k = ([int(x) for x in cu_seqlens_k.tolist()]
            if cu_seqlens_k is not None else cu_q)
    outs = []
    for i in range(len(cu_q) - 1):
        qi = q[cu_q[i]:cu_q[i + 1]].transpose(0, 1).unsqueeze(0)
        ki = k[cu_k[i]:cu_k[i + 1]].transpose(0, 1).unsqueeze(0)
        vi = v[cu_k[i]:cu_k[i + 1]].transpose(0, 1).unsqueeze(0)
        tq = cu_q[i + 1] - cu_q[i]
        tk = cu_k[i + 1] - cu_k[i]
        mask = (_bottom_right_causal_mask(tq, tk, qi.device)
                if causal else None)
        o = F.scaled_dot_product_attention(
            qi, ki, vi, dropout_p=float(dropout_p or 0.0),
            scale=softmax_scale, attn_mask=mask)
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0) if outs else q


def _stub_index_first_axis(input_matrix, indices):
    """flash_attn.bert_padding.index_first_axis equivalent (pure torch)."""
    import torch
    return input_matrix.index_select(0, torch.as_tensor(indices).long())


def _stub_pad_input(hidden_states, indices, batch, seqlen):
    """flash_attn.bert_padding.pad_input equivalent: scatter packed rows
    back to their original positions, zeros elsewhere (pure torch)."""
    import torch
    out = torch.zeros(batch * seqlen, *hidden_states.shape[1:],
                      dtype=hidden_states.dtype,
                      device=hidden_states.device)
    out.index_copy_(0, torch.as_tensor(indices).long(), hidden_states)
    return out.view(batch, seqlen, *hidden_states.shape[1:])


def _stub_unpad_input(hidden_states, attention_mask):
    """flash_attn.bert_padding.unpad_input equivalent (pure torch; the
    vendor file defines its own _get_unpad_data and does not call this --
    provided for import completeness)."""
    import torch
    import torch.nn.functional as F
    seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen = int(seqlens.max().item()) if seqlens.numel() else 0
    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32),
                       (1, 0))
    return (_stub_index_first_axis(hidden_states.flatten(0, 1), indices),
            indices, cu_seqlens, max_seqlen)


def _stub_unavailable(name):
    def _fn(*args, **kwargs):
        raise RuntimeError(
            f"flash_attn.{name} is stubbed by run_kimi_zh (no torch-2.11 "
            "wheel exists); reaching it means an unshimmed code path -- "
            "report, do not guess")
    return _fn


# Detection contract: the stub carries __version__ so transformers'
# _is_package_available last-resort branch (import module -> __version__,
# no __file__ needed once a version is present) reports flash_attn
# AVAILABLE -- the vendor remote code (modeling_moonshot_kimia.py) then
# imports the WORKING stub functions instead of raising
# "flash attention must be installed". glm4's speech tokenizer imports
# _flash_attention_forward (v5: lazy flash import -- safe) but runs its
# sdpa/eager default (config._attn_implementation never selects flash
# here); verified: glm4 audio codes identical before/after the flip.
_FLASH_STUB_VERSION = "2.8.3"


def install_config_compat_shim() -> None:
    """transformers-5 compat: v5's Qwen2Config replaced the legacy
    ``rope_theta``/``rope_scaling`` attributes with ``rope_parameters``;
    the vendor KimiAudioConfig (4.44-era) passes them through to
    ``super().__init__`` and ``MoonshotAttention`` reads
    ``config.rope_theta``. Re-attach them as plain instance attributes
    when the caller passes them (no-op otherwise; audited: every OTHER
    config read in the vendor modeling is v5-stable)."""
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
    if getattr(Qwen2Config, "_wsb_rope_patched", False):
        return
    orig_init = Qwen2Config.__init__
    Qwen2Config._wsb_rope_orig_init = orig_init

    def _init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        for k in ("rope_theta", "rope_scaling"):
            if k in kwargs and getattr(self, k, None) is None:
                setattr(self, k, kwargs[k])

    Qwen2Config.__init__ = _init
    Qwen2Config._wsb_rope_patched = True


def install_rope_compat_shim() -> None:
    """transformers-5 compat: v5 removed ``position_ids`` from
    ``transformers.models.qwen2.modeling_qwen2.apply_rotary_pos_emb``
    (signature now ``(q, k, cos, sin, unsqueeze_dim=1)``); the vendor
    MoonshotAttention calls it v4-style with the gathered-position
    tensor as the 5th positional arg. Patch the module binding the
    vendor from-import resolves: a 5th positional TENSOR is the v4
    position_ids (already gathered by the caller -> dropped); an INT
    passes through as v5's unsqueeze_dim. The math body is v5's own
    (identical to v4.44: split-half rotate_half)."""
    import transformers.models.qwen2.modeling_qwen2 as q2m
    if getattr(q2m, "_wsb_rope_fn_patched", False):
        return
    import torch
    real = q2m.apply_rotary_pos_emb
    q2m._wsb_rope_orig_fn = real

    def _compat(*args, **kwargs):
        if len(args) >= 5 and torch.is_tensor(args[4]):
            return real(args[0], args[1], args[2], args[3],
                        *args[5:], **kwargs)
        return real(*args, **kwargs)

    q2m.apply_rotary_pos_emb = _compat
    q2m._wsb_rope_fn_patched = True


def install_flash_attn_shims() -> None:
    """Make the vendored Kimi-Audio stack importable+runnable WITHOUT
    flash_attn (no torch-2.11 wheel exists; a source build is out of
    mission scope; the shared venv must not be touched).

    (a) A working ``flash_attn`` stub module: ``flash_attn_func`` /
        ``flash_attn_varlen_func`` as exact-softmax SDPA equivalents
        (bottom-right causal alignment == flash-attn >= 2.1 semantics),
        a ``flash_attn.bert_padding`` submodule with pure-torch
        index_first_axis / pad_input / unpad_input, and ``__version__``
        set (detection flips AVAILABLE so the vendor remote code imports
        the stub instead of raising). Unused kernels raise loudly.
    (b) ``WhisperAttention.forward_flash_attn`` (vendored whisper_Lv3
        encoder) replaced with the same exact-softmax SDPA math (its
        layer contract returns an (out, attn_probs) tuple; unit-tested
        against a manual softmax reference).

    Mathematically identical attention to the flash kernels; FP
    accumulation order differs -- documented kernel-level deviation
    (deviation #3 in docs/WSB_KIMI_NOTES.md). The glm4 audio tokenizer
    and every transformers-internal attention path run stock
    sdpa/eager, unshimmed.
    """
    import importlib.machinery
    import sys
    import types
    if "flash_attn" not in sys.modules:
        stub = types.ModuleType("flash_attn")
        stub.__spec__ = importlib.machinery.ModuleSpec("flash_attn",
                                                       loader=None)
        stub.__version__ = _FLASH_STUB_VERSION
        stub.flash_attn_func = _stub_flash_attn_func
        stub.flash_attn_varlen_func = _stub_flash_attn_varlen_func
        stub.flash_attn_qkvpacked_func = _stub_unavailable(
            "flash_attn_qkvpacked_func")
        stub.flash_attn_varlen_qkvpacked_func = _stub_unavailable(
            "flash_attn_varlen_qkvpacked_func")
        stub.flash_attn_with_kvcache = _stub_unavailable(
            "flash_attn_with_kvcache")
        bp = types.ModuleType("flash_attn.bert_padding")
        bp.index_first_axis = _stub_index_first_axis
        bp.pad_input = _stub_pad_input
        bp.unpad_input = _stub_unpad_input
        stub.bert_padding = bp
        sys.modules["flash_attn"] = stub
        sys.modules["flash_attn.bert_padding"] = bp
        # fail fast: transformers' detection is lru_cache'd -- clear any
        # stale pre-stub verdict and probe once, so a detection failure
        # surfaces HERE instead of deep inside from_pretrained's remote
        # code exec. (Detection also requires CUDA availability + the
        # declared stub dist-info in ~/wsb_kimi_deps -- runbook §9.)
        try:
            import torch
            from transformers.utils import is_flash_attn_2_available
            if hasattr(is_flash_attn_2_available, "cache_clear"):
                is_flash_attn_2_available.cache_clear()
            if torch.cuda.is_available() and not is_flash_attn_2_available():
                raise RuntimeError(
                    "flash_attn stub did not flip transformers detection "
                    f"(stub.__version__={stub.__version__}; is the stub "
                    "dist-info installed in ~/wsb_kimi_deps?)")
        except ImportError:
            pass
    from kimia_infer.models.tokenizer.whisper_Lv3 import (
        modeling_whisper as mw)
    if getattr(mw.WhisperAttention, "_wsb_sdpa_shimmed", False):
        return

    # (b) -- the whisper encoder's dense path, via the same stub math
    def _sdpa_forward_flash_attn(self, hidden_states, cu_seqlens_q=None,
                                 cu_seqlens_kv=None, max_seqlen_q=None,
                                 max_seqlen_kv=None,
                                 output_attentions=False):
        if cu_seqlens_q is not None:
            raise RuntimeError(
                "whisper SDPA shim covers the dense path only (the "
                "encoder call site passes no cu_seqlens)")
        import torch.nn.functional as F
        bsz, tgt_len, _ = hidden_states.size()

        def _qkv(proj):
            return proj(hidden_states).view(
                bsz, tgt_len, self.num_heads,
                self.head_dim).transpose(1, 2)

        q, k, v = _qkv(self.q_proj), _qkv(self.k_proj), _qkv(self.v_proj)
        mask = (_bottom_right_causal_mask(tgt_len, tgt_len,
                                          hidden_states.device)
                if self.is_decoder else None)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=(self.dropout if self.training else 0.0),
            scale=self.scaling, attn_mask=mask)
        out = out.transpose(1, 2).reshape(bsz, tgt_len, self.embed_dim)
        return out, None

    mw.WhisperAttention.forward_flash_attn = _sdpa_forward_flash_attn
    mw.WhisperAttention._wsb_sdpa_shimmed = True


_TEXT_BOOST: dict | None = None   # {"vec": Tensor|None}; None slot == native


@contextlib.contextmanager
def text_boost(vec):
    """Activate a boost vector for the wrapped decode (None == native)."""
    global _TEXT_BOOST
    prev = _TEXT_BOOST
    _TEXT_BOOST = {"vec": vec}
    try:
        yield
    finally:
        _TEXT_BOOST = prev


def install_sampler_boost_hook() -> None:
    """Patch ``KimiASampler.sample_text_logits`` (idempotent).

    The patched method applies the ACTIVE boost vector (see
    :func:`text_boost`) to the text logits immediately before the native
    sampler body runs, so boost semantics == HotwordBoostProcessor (add
    before rep-penalty/log_softmax/argmax). With no active boost the call
    is forwarded untouched -- bit-identical to upstream.
    """
    from kimia_infer.utils.sampler import KimiASampler
    if getattr(KimiASampler, "_wsb_boost_hooked", False):
        return
    orig = KimiASampler.sample_text_logits

    def _patched(self, logits, recent_tokens=None):
        slot = _TEXT_BOOST
        if slot is not None and slot["vec"] is not None:
            logits = apply_text_boost(logits, slot["vec"])
        return orig(self, logits, recent_tokens)

    KimiASampler.sample_text_logits = _patched
    KimiASampler._wsb_boost_hooked = True


# ---------------------------------------------------------------------------
# frozen backbone wrapper
# ---------------------------------------------------------------------------

def repair_rope_buffers(model, device=None) -> dict:
    """Rebuild the vendor RotaryEmbedding caches after load.

    transformers-5's from_pretrained initializes the remote-code model on
    the META device and copies only PARAMETERS from the checkpoint; the
    vendor ``RotaryEmbedding`` registers its buffers (inv_freq,
    cos_cached, sin_cached) with ``persistent=False`` -- they are NOT in
    the state_dict and remain UNINITIALIZED garbage (verified 2026-12-27:
    NaN/denormal/zero fingerprint on the loaded model vs bit-exact
    standalone CPU construction; ``_kimi_rope_bisect`` artifacts). Every
    attention layer therefore ran with zeroed rope -> ungrounded garbage
    outputs on BOTH checkpoint variants.

    The repair recomputes inv_freq from the module's own (base, dim) and
    the cos/sin cache exactly as the vendor constructor does (CPU
    float32 reference math, then moved to the buffer's device), so the
    repaired buffers match the standalone-construction path to fp32
    rounding. Idempotent; scans every module with a ``rotary_emb``.
    """
    import torch
    fixed, dev_used = 0, None
    for module in model.modules():
        re_ = getattr(module, "rotary_emb", None)
        if re_ is None or not hasattr(re_, "inv_freq"):
            continue
        base = float(re_.base)
        dim = int(re_.dim)
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        cur = re_.inv_freq
        dev = cur.device if (cur.device.type != "meta" and cur.numel()) \
            else (torch.device(device) if device is not None
                  else torch.device("cpu"))
        dev_used = str(dev)
        inv = inv.to(dev)
        t = torch.arange(int(re_.max_seq_len_cached), device=dev,
                         dtype=inv.dtype)
        freqs = torch.einsum("i,j->ij", t, inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        re_.inv_freq = inv
        re_.cos_cached = emb.cos().float().to(dev)
        re_.sin_cached = emb.sin().float().to(dev)
        fixed += 1
    return {"fixed": fixed, "device": dev_used}


def scan_nonfinite_buffers(stack) -> dict:
    """Non-finite count per named buffer across a stack of modules
    (post-repair sanity: everything must be finite)."""
    import torch
    out = {}
    for i, mod in enumerate(stack):
        bad = {}
        for name, buf in mod.named_buffers():
            if buf.is_floating_point() and buf.numel():
                n = int((~torch.isfinite(buf)).sum())
                if n:
                    bad[name] = n
        if bad:
            out[f"stack[{i}]"] = bad
    return out


class KimiZhBackbone:
    """Frozen Kimi-Audio-7B backbone + ASR prompt/decode wrappers.

    Load style: DIRECTORY (``~/models_hf/moonshotai--Kimi-Audio-7B``),
    never an HF hub id (parent infra notice 2026-12-27: the hub cache is
    deprecated for this mission; the curl-resume mirror feeds that dir).
    Everything (7B LLM, GLM-4-Voice audio tokenizer, whisper-large-v3
    continuous-feature encoder) is frozen; nothing trains.
    """

    def __init__(self, model_dir=MODEL_DIR, repo_dir=KIMI_REPO,
                 device=None, glm4_dir=GLM4_DIR):
        import torch
        self.repo_dir = str(repo_dir)
        if self.repo_dir not in sys.path:
            sys.path.insert(0, self.repo_dir)
        # flash_attn is uninstallable here (no torch-2.11 wheel): stub +
        # SDPA shim BEFORE any vendor import (whisper_Lv3 hard-imports it).
        install_flash_attn_shims()
        # transformers-5 compat shims: vendor TikTokenTokenizer init
        # order + Qwen2Config rope_theta passthrough + qwen2
        # apply_rotary_pos_emb signature (vendor calls it v4-style)
        install_tokenizer_compat_shim()
        install_config_compat_shim()
        install_rope_compat_shim()
        self._patch_glm4_dir(glm4_dir)
        from kimia_infer.api.kimia import KimiAudio
        self.device = (device if device is not None
                       else torch.device(
                           "cuda" if torch.cuda.is_available() else "cpu"))
        self.ka = KimiAudio(model_path=str(model_dir),
                            load_detokenizer=False)
        # v5 meta-init leaves the vendor rope buffers uninitialized
        # (non-persistent -> not in the checkpoint) -- rebuild them
        # BEFORE anything decodes; scan the whole stack for residuals.
        self.rope_repair = repair_rope_buffers(self.ka.alm)
        buf_scan = scan_nonfinite_buffers([
            self.ka.alm, self.ka.prompt_manager.whisper_model,
            self.ka.prompt_manager.audio_tokenizer])
        if buf_scan:
            log(f"[kimi] WARNING non-finite buffers post-repair: {buf_scan}")
        if self.rope_repair["fixed"] != 34:
            log(f"[kimi] WARNING rope repair touched "
                f"{self.rope_repair['fixed']} modules (expect 34: "
                f"28 main + 6 mimo)")
        self.ka.alm.eval()
        for p in self.ka.alm.parameters():
            p.requires_grad_(False)
        pm = self.ka.prompt_manager
        self.text_tokenizer = pm.text_tokenizer
        self.extra_tokens = self.ka.extra_tokens
        cfg = self.ka.alm.config
        self.kimia_token_offset = int(cfg.kimia_token_offset)
        # NB: no eager len(tokenizer) fallback -- v5 __len__ reads
        # total_vocab_size, which the vendor class (4.44-era) lacks
        vt = getattr(cfg, "kimia_text_output_vocab", None)
        if vt is None:
            vt = (int(self.text_tokenizer.n_words)
                  if hasattr(self.text_tokenizer, "n_words")
                  else int(self.text_tokenizer.vocab_size))
        self.vocab_text = int(vt)
        # suppress the per-utterance tqdm bars (23k decodes of log spam);
        # kimi.py calls tqdm.tqdm(...) -- swap the module attribute only.
        try:
            import kimia_infer.api.kimia as kia
            kia.tqdm = _QuietTqdmModule()
        except Exception:  # noqa: BLE001 -- cosmetics must never break a run
            pass
        install_sampler_boost_hook()

    @staticmethod
    def _patch_glm4_dir(glm4_dir) -> None:
        """Redirect the hardcoded ``THUDM/glm-4-voice-tokenizer`` hub id to
        the local mirror directory (parent infra: directory-style loads;
        the hub path would re-download at runtime). No-op when the local
        dir is absent (upstream hub behavior preserved).
        """
        import kimia_infer.api.prompt_manager as pmm
        from kimia_infer.models.tokenizer.glm4_tokenizer import Glm4Tokenizer
        local = str(glm4_dir)
        if not Path(local).exists():
            return

        class _LocalGlm4Tokenizer(Glm4Tokenizer):
            def __init__(self, tokenizer_path="THUDM/glm-4-voice-tokenizer",
                         *a, **k):
                if str(tokenizer_path) == "THUDM/glm-4-voice-tokenizer":
                    tokenizer_path = local
                super().__init__(tokenizer_path, *a, **k)

        pmm.Glm4Tokenizer = _LocalGlm4Tokenizer

    # -- prompt build (native upstream; hoisted to a disk cache) -----------

    def utt_wav_path(self, set_name: str, idx: int) -> Path:
        return WAV_DIR / f"{set_name}_{idx:04d}.wav"

    def ensure_wav(self, set_name: str, idx: int, wave) -> Path:
        """Persist one harness waveform for the native path-based prompt
        flow (GLM-4 tokenization + whisper features read the file via
        librosa). Atomic write; stable (set, idx) keying."""
        import soundfile as sf
        p = self.utt_wav_path(set_name, idx)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp.wav")
            sf.write(tmp, np.asarray(wave, dtype=np.float32), 16000)
            tmp.replace(p)
        return p

    def build_prompt(self, wav_path: Path) -> dict:
        """Native ``KimiAPromptManager.get_prompt`` build (chat template +
        GLM-4 audio codes + whisper continuous features), tensors to CPU
        for the disk cache. Mirrors ``KimiAudio.generate``'s message
        construction (instruction + audio, output_type="text")."""
        messages = [
            {"role": "user", "message_type": "text",
             "content": ASR_INSTRUCTION},
            {"role": "user", "message_type": "audio",
             "content": str(wav_path)},
        ]
        hist = self.ka.prompt_manager.get_prompt(messages,
                                                 output_type="text")
        audio_ids, text_ids, cont_mask, _, _ = hist.to_tensor()
        return {"audio_ids": audio_ids, "text_ids": text_ids,
                "cont_mask": cont_mask,
                "cont_feat": [f.detach().cpu() for f
                              in hist.continuous_feature]}

    # -- decode -------------------------------------------------------------

    def decode_prompt(self, prompt: dict, boost_vec=None) -> str:
        """One utterance's ASR text: the native ``_generate_loop`` tail of
        ``KimiAudio.generate`` with the prompt build hoisted to the disk
        cache. ``boost_vec``: (vocab_text,) float tensor or None (native).
        """
        import torch
        ka = self.ka
        dev = torch.cuda.current_device()
        audio_ids = prompt["audio_ids"].to(dev)
        text_ids = prompt["text_ids"].to(dev)
        cont_mask = prompt["cont_mask"].to(dev)
        feats = [f.to(dev) for f in prompt["cont_feat"]]
        max_new = 7500 - audio_ids.shape[1]
        max_new = min(max_new, MAX_NEW_TOKENS_CAP)  # buffer-overflow guard
        with text_boost(boost_vec):
            _, text_tokens = ka._generate_loop(
                audio_input_ids=audio_ids,
                text_input_ids=text_ids,
                max_new_tokens=max_new,
                audio_top_k=5,
                audio_temperature=GEN_CONFIG["audio_temperature"],
                audio_repetition_penalty=1.0,
                audio_repetition_window_size=64,
                text_top_k=GEN_CONFIG["text_top_k"],
                text_temperature=GEN_CONFIG["text_temperature"],
                text_repetition_penalty=GEN_CONFIG[
                    "text_repetition_penalty"],
                text_repetition_window_size=GEN_CONFIG[
                    "text_repetition_window_size"],
                is_continuous_mask=cont_mask,
                continous_feature=feats,
                output_type="text",
            )
        # replicate KimiAudio.generate()'s text-token filter EXACTLY: the
        # vendor loop feeds back unfiltered sampled ids, and generate()
        # drops ids >= kimia_token_offset (audio-code space) before
        # detokenizing. (The vendor tuple order (text_logits,
        # audio_logits, cache) vs the caller's (audio, text, cache)
        # unpacking is upstream's shipped combination -- used VERBATIM,
        # never "fixed": transcription tokens are whatever
        # sample_text_logits receives.)
        text_tokens = [t for t in text_tokens if t < self.kimia_token_offset]
        return ka.detokenize_text(text_tokens)


class _QuietTqdmModule:
    """Drop-in for ``tqdm.tqdm`` that yields the iterable un-decorated."""

    @staticmethod
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else iter(())


# ---------------------------------------------------------------------------
# prompt disk cache (arm-independent preprocessing; shared by workers)
# ---------------------------------------------------------------------------

def prompt_cache_path(set_name: str) -> Path:
    return CACHE_DIR / f"prompt_cache_zh_{set_name}.pt"


def _prompt_meta(set_name: str, n_items: int) -> dict:
    return {"set": set_name, "n_items": n_items,
            "instruction": ASR_INSTRUCTION, "output_type": "text",
            "basis_id": BASIS_ID, "rev": REV}


def build_prompt_cache(set_name: str, waves: list, limit: int = 0) -> Path:
    """GPU stage: wavs -> native prompts -> stamped disk cache.

    Idempotent per (set, limit): an existing cache whose meta matches is
    reused; a meta mismatch (different item count / instruction / basis)
    raises -- prompt construction is part of the decode basis.
    """
    import torch
    bb = KimiZhBackbone()
    n = len(waves) if not limit else min(limit, len(waves))
    path = prompt_cache_path(set_name)
    if path.exists():
        blob = torch.load(path, map_location="cpu")
        if blob.get("meta") == _prompt_meta(set_name, n):
            log(f"[prompts] {set_name}: cache hit ({n} items)")
            return path
        raise RuntimeError(
            f"prompt cache meta mismatch: {path} "
            f"(have {blob.get('meta')}, want {_prompt_meta(set_name, n)}) "
            f"-- delete the cache to rebuild")
    items = {}
    t0 = time.time()
    for i in range(n):
        p = bb.ensure_wav(set_name, i, waves[i])
        items[str(i)] = bb.build_prompt(p)
        if (i + 1) % 50 == 0 or i + 1 == n:
            log(f"[prompts:{set_name}] {i + 1}/{n} "
                f"({time.time() - t0:.0f}s)")
    blob = {"meta": _prompt_meta(set_name, n), "items": items}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)
    log(f"[prompts] {set_name}: saved {n} items -> {path}")
    return path


def load_prompt_cache(set_name: str, n_items: int | None = None) -> list:
    """Load the prompt cache (ordered by utterance index); enforce meta.

    ``n_items`` (when given) slices/validates: the cache must hold AT
    LEAST n_items entries and its meta must match the full-set basis.
    """
    import torch
    path = prompt_cache_path(set_name)
    if not path.exists():
        raise FileNotFoundError(
            f"prompt cache missing: {path} -- run --stage prompts first")
    blob = torch.load(path, map_location="cpu")
    meta = blob.get("meta", {})
    for k in ("instruction", "output_type", "basis_id", "rev"):
        if meta.get(k) != _prompt_meta(set_name, meta.get("n_items", -1))[k]:
            raise RuntimeError(f"prompt cache meta mismatch ({k}): {path}")
    items = blob["items"]
    total = int(meta.get("n_items", len(items)))
    if n_items is None:
        n_items = total
    if n_items > total:
        raise RuntimeError(
            f"prompt cache {set_name}: want {n_items} items, cache has "
            f"{total} -- rebuild with --stage prompts")
    return [items[str(i)] for i in range(n_items)]


# ---------------------------------------------------------------------------
# decode (cached; batch pinned 1 -- part of the tag)
# ---------------------------------------------------------------------------

def n_tag_for(arm: str, n: int) -> int:
    """no_gate injects NOTHING at any N (run_v2_core returns [[]] x items),
    so its decode is N-invariant: cache once under the canonical n=0 tag
    instead of re-decoding identical hypotheses per N (documented)."""
    return 0 if arm == "no_gate" else n


def cache_path_for(arm: str, alpha: float, seed: int, n: int,
                   set_name: str, batch: int, n_rows: int) -> Path:
    """Decode-cache path identifying EVERY decode-affecting knob.

    Tag contract (provenance unit-tested): arm / alpha / seed / N
    (n_tag-normalized for no_gate) / batch / set / rev marker / row count
    -- the wsb_zh convention. Generation config lives in the blob and is
    loader-enforced (Kimi has no rep-penalty knob; GEN_CONFIG replaces
    the FireRed ``rp`` tag fragment).
    """
    tag = (f"kimi_{arm}_a{alpha:g}_s{seed}_n{n_tag_for(arm, n)}"
           f"_b{batch}_{set_name}_{REV}")
    return CACHE_DIR / f"dec_{tag}_n{n_rows}.json"


def load_decode_cache(path: Path, n_rows: int, alpha: float,
                      batch: int) -> list[str]:
    """Load a decode cache; enforce the full provenance contract.

    Raises:
        RuntimeError: On alpha / batch / gen-config / row-count mismatch
            (a cache written under different decode knobs must never be
            reused silently).
    """
    blob = json.loads(path.read_text(encoding="utf-8"))
    if float(blob.get("alpha", -1.0)) != float(alpha):
        raise RuntimeError(f"decode cache alpha mismatch: {path}")
    if int(blob.get("batch", -1)) != int(batch):
        raise RuntimeError(f"decode cache batch mismatch: {path}")
    if blob.get("gen_config") != GEN_CONFIG:
        raise RuntimeError(f"decode cache gen_config mismatch: {path}")
    if len(blob["rows"]) != n_rows:
        raise RuntimeError(f"decode cache row count mismatch: {path}")
    return [str(t) for t in blob["rows"]]


def boost_vec_for(bb, words: list[str], alpha: float):
    """(V,) boost vector for one utterance, or None when nothing is
    injected (fusion neutrality: empty list == native decode)."""
    if not any(words):
        return None
    return kimi_build_boost(bb.text_tokenizer, [words], alpha,
                            bb.vocab_text)[0]


def decode_set_cached(bb, prompts: list, arm: str, alpha: float, seed: int,
                      n: int, set_name: str, inj_lists: list[list[str]],
                      batch: int) -> list[str]:
    """Decode (or load cached) raw hypothesis texts for one arm config.

    Single-stream (batch pinned 1): one prompt at a time through the
    native loop; per-utterance boost vector from that item's injection
    list. Progress logged every 25 utterances.
    """
    path = cache_path_for(arm, alpha, seed, n, set_name, batch,
                          len(prompts))
    if path.exists():
        return load_decode_cache(path, len(prompts), alpha, batch)
    if bb is None:
        raise RuntimeError(
            f"decode cache missing: {path} -- run --stage decode first "
            f"(the eval stage never decodes)")
    rows: list[str] = []
    t0 = time.time()
    for i, prompt in enumerate(prompts):
        words = inj_lists[i] if i < len(inj_lists) else []
        vec = boost_vec_for(bb, words, alpha)
        rows.append(bb.decode_prompt(prompt, vec))
        if (i + 1) % 25 == 0 or i + 1 == len(prompts):
            log(f"[decode:{path.stem}] {i + 1}/{len(prompts)} "
                f"({time.time() - t0:.0f}s)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blob = {"alpha": alpha, "batch": batch, "arm": arm, "seed": seed,
            "n": n, "n_tag": n_tag_for(arm, n), "set": set_name,
            "basis_id": BASIS_ID, "rev": REV, "gen_config": GEN_CONFIG,
            "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return rows


def decode_configs(seeds: list, ns: list, arms: list,
                   alpha: float = ALPHA_DEFAULT) -> list:
    """Enumerate (arm, alpha, seed, n, set) decode configs, deduplicated
    by their cache identity (no_gate collapses across N). Sorted, so
    ``cfgs[shard::workers]`` partitions deterministically across workers.
    """
    seen: set = set()
    out = []
    for seed in seeds:
        for n in ns:
            for arm in arms:
                key = (arm, alpha, seed, n_tag_for(arm, n))
                if key in seen:
                    continue
                seen.add(key)
                for set_name in ("pos", "anti"):
                    out.append((arm, alpha, seed, n, set_name))
    return sorted(out)


# ---------------------------------------------------------------------------
# eval (shared zh_lang boundary) -- CPU-only, caches required
# ---------------------------------------------------------------------------

def evaluate_blocks(pos_refs, pos_hyps_texts, pos_items, bias_pos,
                    anti_refs, anti_hyps_texts, bias_anti) -> dict:
    """One arm's metric block at the canonical boundary.

    Verbatim mirror of the FireRed WSB runner: tokenizes raw decoded
    texts with ``run_afgbias_firered._harness_hyp_tokens`` (the 5f66c10
    fix site) and delegates to ``_harness_metrics`` -- the SAME function
    the AFG harness sweep and run_v2_zh use, so per_item export /
    precision / pooled overall_cer / anti-FA rules are runner-agnostic
    (parity unit-tested).
    """
    pos_hyps = R._harness_hyp_tokens(pos_hyps_texts)
    anti_hyps = R._harness_hyp_tokens(anti_hyps_texts)
    return R._harness_metrics(pos_refs, pos_hyps, pos_items, bias_pos,
                              anti_refs, anti_hyps, bias_anti)


def harness_refs():
    """Canonical refs for the inserted_zh harness (runner-identical build).

    Verbatim mirror of the FireRed WSB runner / run_afgbias_firered.
    eval_harness: spoken references with bias spans from the aishell_test
    segment durations + wav-length fallback; anti refs = tokenize_zh.
    """
    pos_waves, pos_items = harness_items("e2e_pos")
    anti_waves, anti_items = harness_items("e2e_anti")
    seg_dur = {str(m["id"]): float(m.get("duration_s", 0.0))
               for m in json.loads(
                   (DATA_DIR / "segments" / "aishell_test.json"
                    ).read_text(encoding="utf-8"))}
    pos_refs, pos_spans = [], []
    for it, w in zip(pos_items, pos_waves):
        r, s = zh_lang.build_spoken_reference_zh(
            it, seg_dur, audio_dur_s=float(len(w)) / 16000.0)
        pos_refs.append(r)
        pos_spans.append(s)
    anti_refs = [zh_lang.tokenize_zh(it.get("text", ""))
                 for it in anti_items]
    return (pos_waves, pos_items, pos_refs, pos_spans,
            anti_waves, anti_items, anti_refs)


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[1]),
             "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip() or None
    except Exception:  # noqa: BLE001 -- provenance must never crash a run
        return None


def _repo_head(repo_dir) -> str | None:
    """Upstream Kimi-Audio checkout era (the decode path is vendor code)."""
    try:
        return subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _results_path(seed: int) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    return OUT_ROOT / f"kimi_zh_results_s{seed}__kimizh.json"


# ---------------------------------------------------------------------------
# stage: smoke
# ---------------------------------------------------------------------------

def stage_smoke(args) -> int:
    import torch
    bb = KimiZhBackbone()
    lm_head = bb.ka.alm.lm_head
    mimo = bb.ka.alm.mimo_output
    log(f"[smoke] vocab_text={bb.vocab_text} offset={bb.kimia_token_offset} "
        f"n_words={int(bb.text_tokenizer.n_words)} repo={bb.repo_dir} "
        f"head_widths: lm_head={lm_head.out_features} "
        f"mimo_output={mimo.out_features} config.vocab="
        f"{bb.ka.alm.config.vocab_size}")
    # B1.1 tokenizer adaptation: round-trip on a pool sample
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json"
                        ).read_text(encoding="utf-8"))
    sample = vocab["core"][:50] + vocab["distractors"][:50]
    rt = sum(1 for w in sample
             if bb.text_tokenizer.decode(kimi_word_ids(
                 bb.text_tokenizer, w)) == w)
    log(f"[smoke] hotword id round-trip: {rt}/{len(sample)}")
    # prompts: 4 e2e_pos wavs through the native build
    pos_waves, pos_items = harness_items("e2e_pos")
    wavs = pos_waves[:4]
    prompts = [bb.build_prompt(bb.ensure_wav("smoke", i, w))
               for i, w in enumerate(wavs)]
    texts = [bb.decode_prompt(p, None) for p in prompts]
    ok = all(len(t.strip()) > 0 for t in texts)
    log(f"[smoke] unbiased decode non-empty: {ok} "
        f"sample={texts[0][:40]!r}")
    # boost alignment: the item's true word, boosted hard
    p0 = prompts[0]
    true_w = pos_items[0].get("word") or vocab["core"][0]
    vec = boost_vec_for(bb, [true_w], 2.0)
    ids = kimi_word_ids(bb.text_tokenizer, true_w)
    aligned = (vec is not None
               and all(float(vec[i]) == 2.0 for i in ids)
               and float(vec.sum()) == 2.0 * len(set(ids)))
    texts_b = [bb.decode_prompt(p0, vec)]
    boost_ok = len(texts_b[0].strip()) > 0
    # neutrality: zero-boost == native, bit-identical
    t_none = bb.decode_prompt(p0, None)
    t_zero = bb.decode_prompt(p0, torch.zeros(bb.vocab_text))
    neutral = (t_none == t_zero == texts[0])
    log(f"[smoke] boost decode non-empty: {boost_ok} "
        f"aligned(true_word={true_w!r}, ids={ids[:6]}...): {aligned} "
        f"zero-boost neutrality: {neutral} sample={texts_b[0][:40]!r}")
    # gate protocol dry check (CPU): thresholds resolve from the caches
    thr = resolve_thresholds(ns=(0, 100))
    gate_ok = (isinstance(thr.get("car_word"), dict)
               and ("car", 0) in thr.get("utt", {})
               and thr.get("jepa_word_gate") is not None)
    log(f"[smoke] gate thresholds resolve (cf4e191 rule): {gate_ok} "
        f"utt keys={sorted(thr.get('utt', {}).keys())}")
    passed = ok and boost_ok and aligned and neutral and gate_ok \
        and rt == len(sample)
    log(f"[smoke] PASS={passed}")
    return 0 if passed else 1


# ---------------------------------------------------------------------------
# stage: prompts (one-time GPU preprocessing)
# ---------------------------------------------------------------------------

def stage_prompts(args) -> int:
    pos_waves, _ = harness_items("e2e_pos")
    anti_waves, _ = harness_items("e2e_anti")
    build_prompt_cache("pos", pos_waves, args.limit_harness)
    build_prompt_cache("anti", anti_waves, args.limit_harness)
    return 0


# ---------------------------------------------------------------------------
# stage: decode (shardable across worker processes)
# ---------------------------------------------------------------------------

def stage_decode(args) -> int:
    bb = KimiZhBackbone()
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json"
                        ).read_text(encoding="utf-8"))
    pos_items = json.loads((DATA_DIR / "inserted_zh" / "e2e_pos.json"
                            ).read_text(encoding="utf-8"))
    anti_items = json.loads((DATA_DIR / "inserted_zh" / "e2e_anti.json"
                             ).read_text(encoding="utf-8"))
    if args.limit_harness:
        pos_items = pos_items[:args.limit_harness]
        anti_items = anti_items[:args.limit_harness]
    ns = tuple(sorted({n if n in V2Z.UTT_CAL_NS else 100
                       for n in args.n_sweep} | {0}))
    thr = resolve_thresholds(ns=ns)
    prompts = {"pos": load_prompt_cache("pos", len(pos_items)),
               "anti": load_prompt_cache("anti", len(anti_items))}
    arms = list(args.arms) if args.arms else list(ARMS_DEFAULT)
    alphas = ([args.alpha] if not args.alphas
              else [args.alpha] + list(args.alphas))
    cfgs = decode_configs(args.seeds, args.n_sweep, arms)
    mine = cfgs[args.shard::args.workers]
    log(f"[decode] shard {args.shard}/{args.workers}: {len(mine)}/{len(cfgs)} "
        f"configs; arms={arms} seeds={args.seeds} N={args.n_sweep} "
        f"alpha={args.alpha} batch={args.batch}")
    for (arm, alpha, seed, n, set_name) in mine:
        items = pos_items if set_name == "pos" else anti_items
        inj = injections_for(arm, seed, n, set_name, thr, items, vocab)
        decode_set_cached(bb, prompts[set_name], arm, alpha, seed, n,
                          set_name, inj, args.batch)
    return 0


# ---------------------------------------------------------------------------
# stage: eval (CPU-only)
# ---------------------------------------------------------------------------

def stage_eval(args) -> int:
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json"
                        ).read_text(encoding="utf-8"))
    (pos_waves, pos_items, pos_refs, _pos_spans,
     anti_waves, anti_items, anti_refs) = harness_refs()
    if args.limit_harness:
        pos_waves, pos_items = pos_waves[:args.limit_harness], \
            pos_items[:args.limit_harness]
        anti_waves, anti_items = anti_waves[:args.limit_harness], \
            anti_items[:args.limit_harness]
    ns = tuple(sorted({n if n in V2Z.UTT_CAL_NS else 100
                       for n in args.n_sweep} | {0}))
    thr = resolve_thresholds(ns=ns)
    arms = list(args.arms) if args.arms else list(ARMS_DEFAULT)
    alphas = ([args.alpha] if not args.alphas
              else [args.alpha] + list(args.alphas))
    log(f"[eval] n_pos={len(pos_items)} n_anti={len(anti_items)} "
        f"seeds={args.seeds} N={args.n_sweep} arms={arms} "
        f"alpha={args.alpha} batch={args.batch} ns={ns}")
    # pre-flight: every needed decode cache must exist (eval never decodes)
    n_pos_rows = len(pos_items)
    n_anti_rows = len(anti_items)
    missing = []
    for seed in args.seeds:
        for n in ns:
            for arm in arms:
                for alpha in alphas:
                    for set_name, rows in (("pos", n_pos_rows),
                                           ("anti", n_anti_rows)):
                        p = cache_path_for(arm, alpha, seed, n, set_name,
                                           args.batch, rows)
                        if not p.exists():
                            missing.append(p.name)
    if missing:
        raise SystemExit(
            f"[eval] {len(missing)} decode cache(s) missing -- run "
            f"--stage decode first, e.g.: {missing[:4]} ...")
    # prompts are loaded ONCE per set (the decode stage guarantees every
    # cache exists; eval only needs the row counts + miss-path payload)
    pos_prompts = load_prompt_cache("pos", n_pos_rows)
    anti_prompts = load_prompt_cache("anti", n_anti_rows)

    for seed in args.seeds:
        path = _results_path(seed)
        results = {"meta": {"basis_id": BASIS_ID,
                            "model": str(MODEL_DIR),
                            "backbone": GEN_CONFIG["backbone"],
                            "gen_config": GEN_CONFIG,
                            "batch": args.batch,
                            "primary_alpha": args.alpha,
                            "fixes_era": FIXES_ERA,
                            "git_head": _git_head(),
                            "kimi_repo_head": _repo_head(KIMI_REPO),
                            "gate_protocol": ("run_v2_zh thresholds "
                                              "(cf4e191 rank fallback) + "
                                              "Dec-23 e2e_scores caches "
                                              "(backbone-agnostic disc/CAR "
                                              "scores; see runner docstring)"),
                            "seeds": [seed],
                            "n_sweep": list(args.n_sweep),
                            "arms": arms,
                            "alphas": alphas,
                            "gpu": str(get_device()),
                            "written_utc": time.strftime(
                                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                   "seed_results": {}}
        if path.exists() and not args.no_cache:
            results = json.loads(path.read_text(encoding="utf-8"))
        prev = results["meta"].get("n_sweep", [])
        results["meta"]["n_sweep"] = sorted(set(prev) | set(args.n_sweep))
        # merge arm/alpha coverage across runs (the per-seed file is
        # merge-safe; meta must reflect ALL of it)
        results["meta"]["arms"] = sorted(
            set(results["meta"].get("arms", [])) | set(arms))
        results["meta"]["alphas"] = sorted(
            set(results["meta"].get("alphas", [])) | set(alphas))
        results["seed_results"] = results.get("seed_results", {})

        for n in args.n_sweep:
            bias_pos = build_bias_lists_zh_local(pos_items, vocab, n,
                                                 seed=seed)
            bias_anti = build_bias_lists_zh_local(anti_items, vocab, n,
                                                  seed=seed + 7919)
            for arm in arms:
                for alpha in alphas:
                    key = (arm if alpha == args.alpha
                           else f"{arm}_a{alpha:g}")
                    inj_pos = injections_for(arm, seed, n, "pos", thr,
                                             pos_items, vocab)
                    inj_anti = injections_for(arm, seed, n, "anti", thr,
                                              anti_items, vocab)
                    hyps_pos = decode_set_cached(
                        None, pos_prompts, arm,
                        alpha, seed, n, "pos", inj_pos, args.batch)
                    hyps_anti = decode_set_cached(
                        None, anti_prompts, arm,
                        alpha, seed, n, "anti", inj_anti, args.batch)
                    blk = evaluate_blocks(pos_refs, hyps_pos, pos_items,
                                          bias_pos, anti_refs, hyps_anti,
                                          bias_anti)
                    results["seed_results"].setdefault(
                        str(n), {})[key] = blk
                    log(f"[eval] seed={seed} N={n} {key}: "
                        f"R={blk['hotword_recall']} "
                        f"P={blk.get('hotword_precision')} "
                        f"FA={blk['anti_false_accept']} "
                        f"CER={blk['cer']}")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(path)
        log(f"[eval] saved -> {path.name}")
    return 0


# ---------------------------------------------------------------------------
# stage: analyze
# ---------------------------------------------------------------------------

def stage_analyze(args) -> int:
    agg: dict = {}
    for seed in args.seeds:
        path = _results_path(seed)
        if not path.exists():
            log(f"[analyze] missing {path.name} -- skipped")
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        for n_s, arms in blob.get("seed_results", {}).items():
            for arm, block in arms.items():
                agg.setdefault((int(n_s), arm), []).append(block)
    if not agg:
        log("[analyze] no results to aggregate")
        return 1
    summary = {}
    lines = [f"# WS-B ZH (Kimi-Audio-7B-{MODEL_VARIANT} basis {BASIS_ID}) "
             "summary (mean+-std over seeds)", ""]
    header = ("| N | arm | recall | F1 | precision | anti-FA | CER | "
              "overall CER |")
    lines += [header, "|---|---|---|---|---|---|---|---|"]
    keys = ("hotword_recall", "hotword_f1", "hotword_precision",
            "anti_false_accept", "cer", "overall_cer")
    for (n_bias, arm), blocks in sorted(agg.items()):
        def _ms(key):
            vals = [b[key] for b in blocks if b.get(key) is not None]
            return (round(float(np.mean(vals)), 4),
                    round(float(np.std(vals)), 4)) if vals else (None, None)
        means = {k: _ms(k) for k in keys}
        summary[f"{n_bias}:{arm}"] = {
            "n_seeds": len(blocks),
            **{k: {"mean": v[0], "std": v[1]} for k, v in means.items()},
        }

        def _cell(t):
            return f"{t[0]:.4f}+-{t[1]:.4f}" if t[0] is not None else "--"
        lines.append(
            f"| {n_bias} | {arm} | {_cell(means['hotword_recall'])} | "
            f"{_cell(means['hotword_f1'])} | "
            f"{_cell(means['hotword_precision'])} | "
            f"{_cell(means['anti_false_accept'])} | {_cell(means['cer'])} | "
            f"{_cell(means['overall_cer'])} |")
    lines += ["", f"Basis: {BASIS_ID} -- Kimi-Audio-7B-{MODEL_VARIANT} "
              "frozen, "
              "greedy text decode (temp 0.0, rep 1.0), batch pinned 1 "
              "(upstream single-stream loop), gate protocol = run_v2_zh "
              "verbatim (backbone-agnostic disc/CAR scores), injection = "
              "logits-domain boost on Kimi BPE ids via the sampler hook, "
              "shared zh_lang metric boundary.",
              "alpha: primary alpha keeps the bare arm key; sweep keys "
              "carry _a{alpha}. no_gate decodes are N-invariant (empty "
              "injection) and cached under the canonical n0 tag."]
    md = "\n".join(lines)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = (OUT_ROOT / "kimi_zh_summary.json").with_suffix(".tmp")
    tmp.write_text(json.dumps({"meta": {"seeds": list(args.seeds),
                                        "basis_id": BASIS_ID},
                               "summary": summary},
                              ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(OUT_ROOT / "kimi_zh_summary.json")
    (OUT_ROOT / "kimi_zh_summary.md").write_text(md, encoding="utf-8")
    log(f"[analyze] written -> {OUT_ROOT}/kimi_zh_summary.{{json,md}}")
    print(md)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="all",
                    choices=("smoke", "prompts", "decode", "eval",
                             "analyze", "all"))
    ap.add_argument("--seeds", default=",".join(str(s)
                                                for s in SEEDS_DEFAULT))
    ap.add_argument("--n-sweep", default=",".join(str(n)
                                                  for n in N_SWEEP_DEFAULT))
    ap.add_argument("--arms", default="",
                    help="comma-separated subset of " + ",".join(
                        ARMS_DEFAULT) + " (default: all)")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT,
                    help="primary boost magnitude (bare arm key)")
    ap.add_argument("--alphas", default="",
                    help="comma-separated sweep alphas (keys _a{alpha})")
    ap.add_argument("--batch", type=int, default=BATCH_DEFAULT,
                    help="decode batch (CANONICAL pin=1: the upstream "
                         "loop is single-stream; part of the cache tag)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1,
                    help="decode-stage shard count (partition the config "
                         "list across processes)")
    ap.add_argument("--limit-harness", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true",
                    help="recompute per-seed results files (decode cache "
                         "under cache/ is always reused)")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",") if s]
    args.n_sweep = [int(s) for s in args.n_sweep.split(",") if s]
    args.arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    args.alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    unknown = [a for a in args.arms if a not in ARMS_DEFAULT]
    if unknown:
        ap.error(f"unknown arms: {unknown} (valid: {ARMS_DEFAULT})")
    if args.batch != 1:
        ap.error("--batch is pinned to 1: the Kimi-Audio decode loop is "
                 "single-stream by construction (see module docstring)")
    if args.shard < 0 or args.workers < 1 or args.shard >= args.workers:
        ap.error("--shard must be in [0, --workers)")
    return args


def main() -> int:
    args = _parse_args()
    if args.stage == "all":
        rc = stage_smoke(args)
        if rc == 0:
            rc = stage_prompts(args)
        if rc == 0:
            rc = stage_decode(args)
        if rc == 0:
            rc = stage_eval(args)
        if rc == 0:
            rc = stage_analyze(args)
        return rc
    return {"smoke": stage_smoke, "prompts": stage_prompts,
            "decode": stage_decode, "eval": stage_eval,
            "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())