"""OSUM backbone runner (WS-B B1.1/B2.2): the same gate protocol + bias
lists + shared metric boundary as run_wsb_zh_firered.py, decoded on the
frozen OSUM backbone (NWPU ASLP-lab, arXiv:2501.13306: Whisper-style
encoder + Qwen2-7B LLM, multi-task ASR/SRWT/VED/SER/...).

Basis id ``osum-zh-v1`` (docs/WSB_OSUM_NOTES.md): this is a VERSATILITY
evidence backbone -- the §F F.1b ZH main table stays firered-canonical
per the user's track directive. The AFG paper's OSUM numbers are their
protocol and never enter our tables.

BACKBONE-AGNOSTIC GATE PROTOCOL (proven phase-2, reused VERBATIM):
disc/CAR gate scores are hypothesis-free (waveforms + bias lists +
frozen verifier + TTS CAR templates + g2p only -- run_v2_zh.py:312-350 /
run_pivot_e2e.py:231+), so this runner delegates to run_wsb_zh_firered
for thresholds (cf4e191 rank-fallback rule), e2e score caches, injection
lists (run_v2_core.injection_lists), bias lists, harness refs and the
shared zh_lang eval boundary -- zero gate logic re-implemented here.

DECODE BASIS (canonical measurement discipline, documented deviations):
  * generation: GREEDY (num_beams=1, do_sample=False) -- OSUM's released
    ``LLMASR_Model.generate`` hardcodes a sampling config (num_beams=4,
    do_sample=True, top_p=0.9, top_k=5, temperature=1.0, rep=1.05,
    max_new_tokens=400); sampling is not a measurement basis, so the
    runner mirrors their embedding/prompt/BOS-EOS structure but calls
    ``llm.generate`` directly with the canonical greedy config.
  * max_new_tokens=128 (track convention, Whisper-basis parity; their
    sampling-time 400 documented as a deviation).
  * repetition_penalty: exposed knob, default 1.0 (HF default; OSUM's
    1.05 is tuned for their sampling regime). Env ``JEPA_OSUM_REP_PENALTY``;
    part of the decode-cache tag.
  * attention mask: TRUE mask for padded batches (prompt ones + speech
    mask from ``_add_bos_eos``); OSUM's generate() uses an all-ones mask
    which is only correct at batch=1 -- config-level fix, batch-invariance
    smoke-gated (B=1 vs B=chunk texts must be identical).
  * injection: logits-domain uniform boost via cbcb_arms.
    HotwordBoostProcessor over OSUM's Qwen2-family tokenizer (same
    subword encoding family as FireRed; empty-injection chunk -> NO
    processor == first-pass decode; per-item zero rows neutral).
  * features: the OSUM infer_runtime recipe VERBATIM -- torch.stft
    (n_fft 400, hop 160, hann, centered) + ``stft[..., :-1]`` (Whisper
    convention: drops the last time frame -> n//160 output frames) +
    librosa.filters.mel(16000, 400, 80) + log10 clamp-8 + (x+4)/4 +
    transpose (documented fallback: transformers' mel matrix transposed,
    unit-tested allclose against librosa). NOT WhisperFeatureExtractor:
    its 5.x padding behavior is version-dependent (30 s default on
    single calls); the inline recipe keeps frame counts, layout
    (B, T, 80) and normalization exact.
    librosa lives in ~/wsb_osum_deps (--target install; the shared
    .venv-gpu is never touched), on sys.path via setup_osum_imports.
  * weights: parent-managed ~/models_hf/ASLP-lab--OSUM/infer.pt (single
    ~16 GB full-state-dict checkpoint -- the LLM weights are IN it, so
    ``llm_path`` (default /data/apoman/models/Qwen2-7B-Instruct) supplies
    only AutoConfig + tokenizer; Qwen2-family tokenizer identical).
  * ASR prompt: the conf/prompt_config.yaml <TRANSCRIBE> entry that the
    official gradio demo uses as its ASR default (TASK_PROMPT_MAPPING in
    infer_gradio.py): "执行语音识别任务，将音频转换为文字。"

Stages (mirror run_wsb_zh_firered): smoke / eval / analyze / all.
GPU1 only; never touch GPU0 or other agents' jobs.

Usage (server):
    CUDA_VISIBLE_DEVICES=1 ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_osum_zh.py --stage smoke
    CUDA_VISIBLE_DEVICES=1 ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_osum_zh.py --stage all --batch 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cbcb_arms  # noqa: E402  (HotwordBoostProcessor / build_boost_matrix)
import run_afgbias_firered as R  # noqa: E402
import run_v2_zh as V2Z  # noqa: E402
import run_wsb_zh_firered as W  # noqa: E402
import zh_lang  # noqa: E402
from common import DATA_DIR, OUT_DIR, log  # noqa: E402

OUT_ROOT = OUT_DIR / "osum_zh"
CACHE_DIR = OUT_ROOT / "cache"
SEEDS_DEFAULT = list(W.SEEDS_DEFAULT)
N_SWEEP_DEFAULT = (0, 100)
ARMS_DEFAULT = ("no_gate", "always_boost", "car_word_gate", "car_utt_gate",
                "jepa_utt_gate", "jepa_word_gate")
ALPHA_DEFAULT = 1.0
BATCH_DEFAULT = 8       # canonical pin -- part of the decode-cache tag
BASIS_ID = "osum-zh-v1"
FIXES_ERA = W.FIXES_ERA
REV = "rev1"

# Canonical ASR task prompt (OSUM conf/prompt_config.yaml <TRANSCRIBE>
# entry == infer_gradio.py TASK_PROMPT_MAPPING ASR default).
ASR_PROMPT = "执行语音识别任务，将音频转换为文字。"
MAX_NEW_TOKENS = 128
EOS_TOKEN_ID = 151643          # Qwen2 eos (OSUM generate() value)
REP_PENALTY = float(os.environ.get("JEPA_OSUM_REP_PENALTY", "1.0"))

OSUM_REPO = Path(os.environ.get("JEPA_OSUM_REPO",
                                str(Path.home() / "OSUM" / "OSUM")))
OSUM_DEPS = Path(os.environ.get("JEPA_OSUM_DEPS",
                                str(Path.home() / "wsb_osum_deps")))
LLM_PATH = Path(os.environ.get("JEPA_OSUM_LLM",
                               "/data/apoman/models/Qwen2-7B-Instruct"))
# Parent-managed download: ~/models_hf/ASLP-lab--OSUM/infer.pt (curl
# resume loop; wait for the "[dl] ASLP-lab/OSUM/infer.pt done" marker).
CKPT_PATH = Path(os.environ.get("JEPA_OSUM_CKPT",
                                str(Path.home() / "models_hf" /
                                    "ASLP-lab--OSUM" / "infer.pt")))

# ---------------------------------------------------------------------------
# delegation re-exports (ZERO drift: the wsb_zh functions ARE the protocol)
# ---------------------------------------------------------------------------
resolve_thresholds = W.resolve_thresholds
load_e2e_scores = W.load_e2e_scores
injections_for = W.injections_for
harness_refs = W.harness_refs
evaluate_blocks = W.evaluate_blocks


# ---------------------------------------------------------------------------
# OSUM model loading (deferred imports: CPU tests never touch ~/OSUM)
# ---------------------------------------------------------------------------

def ensure_torchaudio_stub() -> bool:
    """Provide a minimal ``torchaudio`` module when it is not installed.

    ``wenet.llm_asr.llmasr_model`` imports torchaudio at module level but
    only USES it inside ``get_embeds_from_wav_path`` (unused by this
    runner; features come from transformers). Guardrail: we never pip
    install into the shared .venv-gpu, so the stub keeps the import
    surface satisfied without touching the shared env.

    Returns:
        True when a stub was installed, False when the real package
        imports fine.
    """
    try:
        import torchaudio  # noqa: F401
        return False
    except ImportError:
        import types
        import importlib.machinery

        def _no_load(*args, **kwargs):
            raise RuntimeError(
                "torchaudio stub: feature extraction unavailable -- the "
                "OSUM runner uses the infer_runtime torch.stft recipe, "
                "never torchaudio paths")

        stub = types.ModuleType("torchaudio")
        stub.__doc__ = ("minimal stub for the wenet import surface (see "
                        "ensure_torchaudio_stub)")
        stub.__path__ = []          # package-like: submodule imports work
        stub.load = _no_load
        stub.save = _no_load
        stub.__version__ = "0.0.0+osum-stub"

        def _make_submodule(name: str, **attrs) -> types.ModuleType:
            """A stub submodule whose functional attrs raise clearly.

            Dunder probes (``__file__`` etc., used by the import
            machinery and dependency checkers) get the standard
            AttributeError protocol; ``__file__ = None`` marks the stub
            namespace-package-style. Non-dunder attribute access raises
            a clear RuntimeError (the real torchaudio APIs are never
            called on the OSUM inference path).
            """
            mod = types.ModuleType(name)
            mod.__path__ = []
            mod.__file__ = None
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
            for key, val in attrs.items():
                setattr(mod, key, val)

            def _getattr(attr: str, _name=name):
                if attr.startswith("__") and attr.endswith("__"):
                    raise AttributeError(attr)
                raise RuntimeError(
                    f"torchaudio stub: {_name}.{attr} called -- the OSUM "
                    f"runner uses the infer_runtime torch.stft recipe, "
                    f"never torchaudio paths")
            mod.__getattr__ = _getattr
            sys.modules[name] = mod
            return mod

        # wenet/__init__ -> wenet.cli.model imports
        # `torchaudio.compliance.kaldi as kaldi` and wenet.utils.ctc_utils
        # imports `torchaudio.functional as F` at module level (their
        # attributes are only CALLED inside unused feature/alignment
        # functions, but the imports must resolve).
        compliance = _make_submodule("torchaudio.compliance")
        kaldi = _make_submodule("torchaudio.compliance.kaldi",
                                fbank=_no_load, compute_mfb=_no_load)
        compliance.kaldi = kaldi
        functional = _make_submodule("torchaudio.functional",
                                     forced_align=_no_load)
        stub.compliance = compliance
        stub.functional = functional
        # A real ModuleSpec keeps importlib introspection (transformers /
        # numba probe __spec__) working against the stub.
        stub.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
        sys.modules["torchaudio"] = stub
        return True


def ensure_whisper_stub() -> bool:
    """Stub ``whisper.tokenizer.LANGUAGES`` for the wenet import surface.

    ``wenet/utils/common.py`` does ``from whisper.tokenizer import
    LANGUAGES`` at module level (WHISPER_LANGS feeds whisper-token
    utilities that the OSUM inference path NEVER calls -- OSUM decodes
    with the Qwen2 tokenizer from ``llm_path``). Process-local stub;
    openai-whisper is deliberately NOT installed (its dep tree --
    numba/tiktoken/more-itertools -- would pollute the shared
    ~/wsb_osum_deps used by parallel agents).
    """
    try:
        from whisper.tokenizer import LANGUAGES  # noqa: F401
        return False
    except ImportError:
        import types
        import importlib.machinery

        pkg = types.ModuleType("whisper")
        pkg.__path__ = []
        pkg.__spec__ = importlib.machinery.ModuleSpec("whisper", None)
        tok = types.ModuleType("whisper.tokenizer")
        tok.__path__ = []
        tok.__spec__ = importlib.machinery.ModuleSpec(
            "whisper.tokenizer", None)
        # Import-surface minimalism: only .keys() is consumed (at import
        # time) by the unused wenet whisper-token utilities.
        tok.LANGUAGES = {"en": "English", "zh": "Chinese"}
        pkg.tokenizer = tok
        sys.modules["whisper"] = pkg
        sys.modules["whisper.tokenizer"] = tok
        return True


def ensure_peft_transformers_compat() -> bool:
    """Satisfy peft's unconditional ``BloomPreTrainedModel`` import.

    transformers 5.x removed Bloom; peft's ``utils/constants.py`` does
    ``from transformers import BloomPreTrainedModel`` at module level.
    A dummy class satisfies the import surface -- peft's LoRA machinery
    for Qwen2 never touches Bloom functionally (verified: import + the
    full OSUM checkpoint loads base_layer + lora_A/B keys).

    IMPORTANT: the presence check uses ``vars(transformers)``, NOT a
    bare attribute probe -- transformers' lazy ``__getattr__`` would
    trigger the (broken, v5) bloom module import, whose chain
    pre-imports torch.distributed._functional_collectives and
    double-registers the wait_tensor autograd kernel, breaking the
    subsequent peft import (empirically bisected 2026-12-27).
    """
    import transformers
    if "BloomPreTrainedModel" in vars(transformers):
        return False
    transformers.BloomPreTrainedModel = type("BloomPreTrainedModel", (), {})
    return True


def install_wenet_path_stub() -> bool:
    """Register ``wenet`` as a path-only package, bypassing __init__.py.

    The wenet fork's package ``__init__`` eagerly imports the full
    CLI/training stack (``wenet.cli.model`` -> ctc_utils/search/common/
    hub/...), which is incompatible with the shared torch 2.11 env:
      (1) the transformers.distributed import path double-registers
          torch.distributed._functional_collectives' wait_tensor
          autograd kernel (RuntimeError when peft imports), and
      (2) squeezeformer/conv2d.py does ``from torch.nn.modules.conv
          import Union`` (removed in torch 2.11).
    The OSUM inference path needs only LEAF modules
    (transformer.encoder, llm_asr.*, utils.*), and every subpackage
    __init__ (transformer/utils/llm_asr/paraformer/efficient_conformer)
    is EMPTY -- so a path-only ``wenet`` package module in sys.modules
    skips the top-level __init__ side effects while keeping all leaf
    imports working. Returns True when the stub was registered.
    """
    import importlib.machinery
    import types
    existing = sys.modules.get("wenet")
    if existing is not None:
        # real package (or a previous stub) already loaded -- leave it
        return False
    wenet_dir = OSUM_REPO / "wenet"
    if not wenet_dir.is_dir():
        raise FileNotFoundError(f"wenet package dir missing: {wenet_dir}")
    pkg = types.ModuleType("wenet")
    pkg.__path__ = [str(wenet_dir)]
    pkg.__spec__ = importlib.machinery.ModuleSpec("wenet", None)
    pkg.__doc__ = ("path-only stub skipping wenet/__init__.py (see "
                   "install_wenet_path_stub)")
    sys.modules["wenet"] = pkg
    return True


def ensure_conv_union_compat() -> bool:
    """torch 2.11 dropped the ``Union`` typing re-export from
    ``torch.nn.modules.conv``.

    ``wenet/squeezeformer/conv2d.py`` (reached via
    ``wenet.utils.class_utils`` -> ``squeezeformer.subsampling`` ->
    ``conv2d``) does ``from torch.nn.modules.conv import _ConvNd,
    _size_2_t, Union, _pair, Tensor, Optional`` -- verified empirically
    that ONLY ``Union`` is missing in torch 2.11. Re-inject
    ``typing.Union`` into that module's namespace: process-local, no
    third-party source edits, no repo clone modifications.
    """
    import typing
    import torch.nn.modules.conv as conv_mod
    if hasattr(conv_mod, "Union"):
        return False
    conv_mod.Union = typing.Union
    return True


def setup_osum_imports() -> None:
    """sys.path for the OSUM repo clone + the isolated deps dir."""
    if not OSUM_REPO.exists():
        raise FileNotFoundError(
            f"OSUM repo not found at {OSUM_REPO} (clone "
            f"https://github.com/ASLP-lab/OSUM there; env JEPA_OSUM_REPO)")
    for p in (str(OSUM_REPO), str(OSUM_DEPS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    ensure_torchaudio_stub()
    ensure_whisper_stub()
    ensure_peft_transformers_compat()
    ensure_conv_union_compat()
    install_wenet_path_stub()


def resolve_ckpt() -> Path:
    """Locate the parent-managed OSUM checkpoint (fail loudly if absent)."""
    if not CKPT_PATH.exists():
        raise FileNotFoundError(
            f"OSUM checkpoint missing: {CKPT_PATH} -- the parent-managed "
            f"download (scripts/wsb_download_resilient.sh) must have "
            f"printed '[dl] ASLP-lab/OSUM/infer.pt done' first "
            f"(log: logs/hf_download_wsb.log)")
    return CKPT_PATH


class OSUMBackbone:
    """Frozen OSUM wrapper exposing the wsb_zh backbone contract.

    Attributes consumed by the shared injection/decode helpers:
    ``tokenizer`` / ``vocab_size`` / ``device`` (W.chunk_processor), plus
    ``model`` / ``speech_token_num`` for :func:`generate_greedy`.
    """

    def __init__(self, model, device: str):
        self.model = model
        self.device = device
        self.tokenizer = model.tokenizer
        self.speech_token_num = int(model.speech_token_num)
        try:
            self.vocab_size = int(model.llama_model.config.vocab_size)
        except AttributeError:
            self.vocab_size = len(self.tokenizer)


_MEL_CACHE: "object | None" = None


def mel_filter_matrix():
    """(80, 201) mel filterbank -- OSUM recipe's librosa matrix.

    Primary: librosa.filters.mel(16000, 400, 80) from ~/wsb_osum_deps.
    Fallback (documented approximation): transformers' Whisper mel
    matrix transposed to (80, 201); unit-tested allclose against
    librosa when both are importable.
    """
    global _MEL_CACHE
    if _MEL_CACHE is not None:
        return _MEL_CACHE
    import numpy as np
    import torch
    try:
        import librosa
        m = librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)
    except ImportError:
        import numpy as np
        from transformers import WhisperFeatureExtractor
        m = np.asarray(WhisperFeatureExtractor().mel_filters).T  # (80,201)
    _MEL_CACHE = torch.from_numpy(np.ascontiguousarray(m)).float()
    return _MEL_CACHE


def osum_features(waves: list, device: str):
    """OSUM infer_runtime feature recipe, verbatim, right-padded batch.

    Per utterance: centered torch.stft(400/160/hann) -> magnitudes[:-1]
    **2 -> librosa mel @ -> log10 clamp(max-8) -> (x+4)/4 -> transpose
    (T, 80). Frames = 1 + n//160 (:func:`mel_frame_count`). The batch is
    right-padded with ZERO mel frames to the chunk longest; ``wavs_len``
    carries the true per-item frame counts so the encoder masks the pad
    (batch-invariance smoke-gated).
    """
    import torch
    filters = mel_filter_matrix().to(device)
    window = torch.hann_window(400, device=device)
    feats = []
    lens = []
    for w in waves:
        waveform = torch.from_numpy(np.asarray(w, dtype=np.float32)
                                    ).to(device)
        stft = torch.stft(waveform, 400, 160, window=window,
                          return_complex=True)
        magnitudes = stft[..., :-1].abs() ** 2
        mel_spec = filters @ magnitudes                    # (80, T)
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        feat = log_spec.transpose(0, 1)                    # (T, 80)
        assert feat.shape[0] == mel_frame_count(len(w))
        feats.append(feat)
        lens.append(feat.shape[0])
    t_max = max(lens)
    padded = torch.zeros(len(waves), t_max, 80, dtype=torch.float32,
                         device=device)
    for i, f in enumerate(feats):
        padded[i, :f.shape[0]] = f.to(device)
    return padded, torch.tensor(lens, dtype=torch.int64, device=device)


# transformers 5.x removed these from AutoModelForCausalLM.from_config's
# pass-through; OSUM's llmasr_model.py (4.x-era) passes all of them.
_LEGACY_FROM_CONFIG_KWARGS = frozenset(
    {"device_map", "trust_remote_code", "output_hidden_states"})


def ensure_qwen_from_config_compat() -> bool:
    """Wrap AutoModelForCausalLM.from_config for transformers 5.x.

    OSUM's llmasr_model.py calls ``from_config(config, torch_dtype=...,
    device_map="auto", trust_remote_code=True, output_hidden_states=
    True)`` -- written for transformers 4.x. In 5.x,
    Qwen2ForCausalLM.__init__ accepts ONLY ``config`` and from_config
    consumes dtype-family kwargs: device_map / trust_remote_code /
    output_hidden_states raise TypeError (verified empirically). Safe
    to drop: hidden_states are never consumed in llmasr_model (the ASR
    path is plain generate -> logits), and device placement is covered
    by the caller's ``model.to(device)`` (the released device_map=
    "auto" only mattered for their multi-GPU demo). ``torch_dtype``
    renames to ``dtype`` (the v5 name; avoids the deprecation path).
    Process-local; no third-party edits. Returns True when installed.
    """
    from transformers import AutoModelForCausalLM
    orig = AutoModelForCausalLM.from_config
    if getattr(orig, "_osum_compat", False):
        return False

    def from_config(config, *args, **kwargs):
        dropped = sorted(k for k in kwargs
                         if k in _LEGACY_FROM_CONFIG_KWARGS)
        for k in dropped:
            kwargs.pop(k)
        if "torch_dtype" in kwargs and "dtype" not in kwargs:
            kwargs["dtype"] = kwargs.pop("torch_dtype")
        if dropped:
            log(f"[osum] from_config compat: dropped {dropped}")
        return orig(config, *args, **kwargs)

    from_config._osum_compat = True
    AutoModelForCausalLM.from_config = from_config
    return True


def load_osum(device: str) -> OSUMBackbone:
    """Build + load the frozen OSUM model from the repo config yaml.

    Config values are read from the OSUM repo's own
    ``conf/config_llm_huawei_base-version.yaml`` at runtime (no
    transcription drift): input_dim / encoder_conf / downsample_rate /
    adapter_type / speech_token_num / lora params. ``llm_path`` is
    overridden to the local Qwen2 dir (the checkpoint carries the full
    state dict, so llm_path supplies config+tokenizer only).
    """
    setup_osum_imports()
    ensure_qwen_from_config_compat()
    import yaml
    from wenet.llm_asr.llmasr_model import LLMASR_Model
    from wenet.transformer.encoder import TransformerEncoder
    from wenet.utils.checkpoint import load_checkpoint

    ckpt = resolve_ckpt()
    conf_path = OSUM_REPO / "conf" / "config_llm_huawei_base-version.yaml"
    cfg = yaml.safe_load(conf_path.read_text(encoding="utf-8"))
    enc_conf = dict(cfg["encoder_conf"])
    enc_out = enc_conf["output_size"]
    encoder = TransformerEncoder(cfg["input_dim"], global_cmvn=None,
                                 **enc_conf)
    stn = int(cfg.get("speech_token_num", 0))
    model = LLMASR_Model(
        encoder=encoder,
        encoder_output_dim=enc_out,
        llm_path=str(LLM_PATH),
        lora=bool(cfg.get("use_lora", False)),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_rank=cfg.get("lora_rank", 8),
        lora_dropout=cfg.get("lora_dropout", 0.1),
        is_inference=True,
        downsample_rate=cfg.get("downsample_rate", 1),
        adapter_type=cfg.get("adapter_type", "lyz"),
        speech_token_num=stn,
        train_speech_out=stn != 0,
    )
    log(f"[osum] loading checkpoint {ckpt} "
        f"({ckpt.stat().st_size / 1e9:.1f} GB)")
    load_checkpoint(model, str(ckpt))
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    bb = OSUMBackbone(model, device)
    log(f"[osum] loaded: vocab={bb.vocab_size} stn={stn} "
        f"rep={REP_PENALTY} max_new_tokens={MAX_NEW_TOKENS}")
    return bb


# ---------------------------------------------------------------------------
# decode (canonical greedy basis; cached; batch in the tag)
# ---------------------------------------------------------------------------

def mel_frame_count(n_samples: int) -> int:
    """OSUM log-mel frame count for n samples (centered stft recipe).

    Contract: torch.stft(center=True, hop=160) yields 1 + n//160 frames,
    and the OSUM/Whisper recipe's ``stft[..., :-1]`` drops the LAST time
    frame -> n//160 output frames (valid for n >= 160; harness audio is
    >= 2.5 s). This matches transformers' WhisperFeatureExtractor count
    (n//160) -- the runner still implements the recipe verbatim for the
    exact librosa mel matrix + normalization + no version-dependent
    padding. Unit-tested against a real torch.stft call.
    """
    return int(n_samples) // 160


def build_attention_mask(prompt_len: int, speech_mask, batch: int,
                         device: str):
    """True attention mask for a padded batch (long dtype).

    OSUM's released generate() builds an ALL-ONES mask -- only correct at
    batch=1 (no speech padding). Padded batches need the real mask:
    prompt ones + the ``_add_bos_eos`` speech mask (bos/eos True, padded
    speech frames False). HF derives position_ids from this mask, so
    padded rows stay positionally equivalent to batch=1 (smoke-gated).
    """
    import torch
    sm = speech_mask.reshape(batch, -1).long()
    ones = torch.ones(batch, prompt_len, dtype=torch.long, device=device)
    return torch.cat([ones, sm], dim=1)


def generate_greedy(bb: OSUMBackbone, waves: list,
                    inj_lists: list[list[str]] | None = None,
                    alpha: float = ALPHA_DEFAULT, rep: float | None = None,
                    batch: int | None = None) -> list[str]:
    """Greedy batch decode on frozen OSUM with optional logits boost.

    Mirrors ``LLMASR_Model.generate``'s structure (encoder -> downsampler
    -> speech token BOS/EOS embeds -> prompt embeds concat -> Qwen2
    generate -> batch_decode) with the canonical measurement basis:
    greedy, exposed repetition penalty, logits-processor injection, true
    padded-batch attention mask, bf16 embed cast (their line).
    """
    import torch
    rep = REP_PENALTY if rep is None else rep
    batch = BATCH_DEFAULT if batch is None else batch
    model = bb.model
    texts: list[str] = []
    for i0 in range(0, len(waves), batch):
        chunk = list(waves[i0:i0 + batch])
        b = len(chunk)
        feats, wavs_len = osum_features(chunk, bb.device)
        speech_embeds, speech_mask = model.get_embedding_from_wav(
            feats, wavs_len)
        speech_embeds, speech_mask, _ = model._add_bos_eos(
            0 + bb.speech_token_num, 1 + bb.speech_token_num,
            speech_embeds, speech_mask, None)
        prompt_ids = bb.tokenizer([ASR_PROMPT],
                                  return_tensors="pt")["input_ids"].to(
            bb.device)
        prompt_embeds = model.embed_tokens(prompt_ids).expand(b, -1, -1)
        embeds = torch.cat([prompt_embeds, speech_embeds], dim=1)
        atts = build_attention_mask(prompt_embeds.shape[1], speech_mask, b,
                                    bb.device)
        if model.embed_tokens.weight.dtype in (torch.float16,
                                               torch.bfloat16):
            embeds = embeds.to(torch.bfloat16)   # mirror OSUM's cast line
        inj_chunk = (inj_lists[i0:i0 + b] if inj_lists is not None
                     else [[] for _ in range(b)])
        proc = W.chunk_processor(bb, inj_chunk, alpha)
        out = model.llama_model.generate(
            inputs_embeds=embeds,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=1,
            do_sample=False,
            min_length=1,
            repetition_penalty=rep,
            attention_mask=atts,
            eos_token_id=EOS_TOKEN_ID,
            # rows that finish early are padded to the batch max with the
            # tokenizer's [PAD] (added by LLMASR_Model.__init__); batch_decode
            # with skip_special_tokens=True strips it. (OSUM's released
            # generate passes pad_token_id=-100 -- the ignore index, not a
            # real pad; at batch=1 it never mattered.)
            pad_token_id=bb.tokenizer.pad_token_id,
            logits_processor=[proc] if proc is not None else None,
        )
        texts.extend(bb.tokenizer.batch_decode(out, add_special_tokens=False,
                                               skip_special_tokens=True))
    return texts


def cache_path_for(arm: str, alpha: float, seed: int, n: int,
                   set_name: str, batch: int, n_rows: int) -> Path:
    """Decode-cache path identifying EVERY decode-affecting knob.

    Tag contract (wsb_zh convention + provenance unit tests): arm /
    alpha / rep_penalty / seed / N / batch / set / rev marker / rows.
    """
    tag = (f"osum_{arm}_a{alpha:g}_rp{REP_PENALTY:g}_s{seed}_n{n}"
           f"_b{batch}_{set_name}_{REV}")
    return CACHE_DIR / f"dec_{tag}_n{n_rows}.json"


def load_decode_cache(path: Path, n_rows: int, rep: float, alpha: float,
                      batch: int) -> list[str]:
    """Load a decode cache; enforce the full provenance contract.

    Raises:
        RuntimeError: On rep_penalty / alpha / batch / row-count mismatch.
    """
    blob = json.loads(path.read_text(encoding="utf-8"))
    if float(blob.get("rep_penalty", -1.0)) != float(rep):
        raise RuntimeError(f"decode cache rep_penalty mismatch: {path}")
    if float(blob.get("alpha", -1.0)) != float(alpha):
        raise RuntimeError(f"decode cache alpha mismatch: {path}")
    if int(blob.get("batch", -1)) != int(batch):
        raise RuntimeError(f"decode cache batch mismatch: {path}")
    if len(blob["rows"]) != n_rows:
        raise RuntimeError(f"decode cache row count mismatch: {path}")
    return [str(t) for t in blob["rows"]]


def decode_set_cached(bb: OSUMBackbone, waves: list, arm: str, alpha: float,
                      seed: int, n: int, set_name: str,
                      inj_lists: list[list[str]], batch: int) -> list[str]:
    """Decode (or load cached) raw hypothesis texts for one arm config."""
    path = cache_path_for(arm, alpha, seed, n, set_name, batch, len(waves))
    if path.exists():
        return load_decode_cache(path, len(waves), REP_PENALTY, alpha,
                                 batch)
    rows = generate_greedy(bb, waves, inj_lists, alpha=alpha, batch=batch)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blob = {"rep_penalty": REP_PENALTY, "alpha": alpha, "batch": batch,
            "arm": arm, "seed": seed, "n": n, "set": set_name,
            "basis_id": BASIS_ID, "rev": REV, "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log(f"[osum:{path.stem}] decoded {len(waves)} utts")
    return rows


# ---------------------------------------------------------------------------
# stage: smoke
# ---------------------------------------------------------------------------

def stage_smoke(args) -> int:
    device = W.get_device()
    bb = load_osum(device)
    pos_waves, pos_items = R.harness_items("e2e_pos")
    wavs = pos_waves[:4]

    # (1) batch invariance: B=1 vs the requested batch size must agree
    #     exactly (greedy + true mask + cumsum position ids).
    texts_b1 = []
    for w in wavs:
        texts_b1.extend(generate_greedy(bb, [w], batch=1))
    texts_bk = generate_greedy(bb, wavs, batch=args.batch)
    invar = texts_b1 == texts_bk
    nonempty = all(len(t.strip()) > 0 for t in texts_bk)
    log(f"[smoke] B=1 vs B={args.batch} identical: {invar} | non-empty: "
        f"{nonempty} | samples={[t[:24] for t in texts_bk[:2]]}")

    # (2) per-item neutrality inside a mixed chunk: empty-injection items
    #     must equal their unbiased decode.
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json"
                        ).read_text(encoding="utf-8"))
    inj = [list(vocab["core"][:3]), [], [], []]
    texts_mix = generate_greedy(bb, wavs, inj_lists=inj, batch=args.batch)
    neutral = texts_mix[1:] == texts_bk[1:]
    loop_guard = all(len(t) < 2000 for t in texts_mix)
    log(f"[smoke] mixed-chunk neutrality (items 1-3 == unbiased): {neutral}"
        f" | boosted item changed: {texts_mix[0] != texts_bk[0]}"
        f" | loop guard: {loop_guard}")

    # (3) gate protocol dry check (CPU, shared caches).
    thr = resolve_thresholds(ns=(0, 100))
    gate_ok = (isinstance(thr.get("car_word"), dict)
               and ("car", 0) in thr.get("utt", {})
               and thr.get("jepa_word_gate") is not None)
    log(f"[smoke] gate thresholds resolve (cf4e191 rule): {gate_ok}")
    ok = invar and nonempty and neutral and loop_guard and gate_ok
    log(f"[smoke] PASS={ok}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# stage: eval
# ---------------------------------------------------------------------------

def stage_eval(args) -> int:
    device = W.get_device()
    bb = load_osum(device)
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
    log(f"[eval] n_pos={len(pos_items)} n_anti={len(anti_items)} "
        f"seeds={args.seeds} N={args.n_sweep} arms={args.arms} "
        f"alpha={args.alpha} sweep={args.alphas or '-'} batch={args.batch} "
        f"rep={REP_PENALTY} ns={ns} prompt={ASR_PROMPT!r}")

    arms = list(args.arms) if args.arms else list(ARMS_DEFAULT)
    alphas = ([args.alpha] if not args.alphas
              else [args.alpha] + list(args.alphas))

    for seed in args.seeds:
        path = _results_path(seed)
        results = {"meta": {"basis_id": BASIS_ID,
                            "backbone": "OSUM (ASLP-lab, arXiv:2501.13306)"
                                        " frozen; Whisper-style encoder + "
                                        "Qwen2-7B LLM",
                            "ckpt": str(CKPT_PATH),
                            "llm_path": str(LLM_PATH),
                            "gen_config": {"greedy": True,
                                           "num_beams": 1,
                                           "do_sample": False,
                                           "max_new_tokens": MAX_NEW_TOKENS,
                                           "repetition_penalty": REP_PENALTY,
                                           "eos_token_id": EOS_TOKEN_ID,
                                           "prompt": ASR_PROMPT,
                                           "attention_mask": "true padded-"
                                                             "batch mask"},
                            "rep_penalty": REP_PENALTY,
                            "batch": args.batch,
                            "primary_alpha": args.alpha,
                            "fixes_era": FIXES_ERA,
                            "git_head": W._git_head(),
                            "gate_protocol": ("run_v2_zh/run_wsb_zh "
                                              "delegation: Dec-23 "
                                              "backbone-agnostic score "
                                              "caches + cf4e191 thresholds"),
                            "seeds": [seed],
                            "n_sweep": list(args.n_sweep),
                            "arms": arms,
                            "alphas": alphas,
                            "gpu": str(device),
                            "written_utc": time.strftime(
                                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                   "seed_results": {}}
        if path.exists() and not args.no_cache:
            results = json.loads(path.read_text(encoding="utf-8"))
        results["meta"]["n_sweep"] = sorted(
            set(results["meta"].get("n_sweep", [])) | set(args.n_sweep))
        results["meta"]["arms"] = sorted(
            set(results["meta"].get("arms", [])) | set(arms))
        results["meta"]["alphas"] = sorted(
            set(results["meta"].get("alphas", [])) | set(alphas))
        results["seed_results"] = results.get("seed_results", {})

        for n in args.n_sweep:
            bias_pos = R.build_bias_lists_zh_local(pos_items, vocab, n,
                                                   seed=seed)
            bias_anti = R.build_bias_lists_zh_local(anti_items, vocab, n,
                                                    seed=seed + 7919)
            for arm in arms:
                for alpha in alphas:
                    key = (arm if alpha == args.alpha
                           else f"{arm}_a{alpha:g}")
                    inj_pos = injections_for(arm, seed, n, "pos", thr,
                                             pos_items, vocab)
                    inj_anti = injections_for(arm, seed, n, "anti", thr,
                                              anti_items, vocab)
                    hyps_pos = decode_set_cached(bb, pos_waves, arm, alpha,
                                                 seed, n, "pos", inj_pos,
                                                 args.batch)
                    hyps_anti = decode_set_cached(bb, anti_waves, arm,
                                                  alpha, seed, n, "anti",
                                                  inj_anti, args.batch)
                    blk = evaluate_blocks(pos_refs, hyps_pos, pos_items,
                                          bias_pos, anti_refs, hyps_anti,
                                          bias_anti)
                    results["seed_results"].setdefault(str(n), {})[key] = blk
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


def _results_path(seed: int) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    return OUT_ROOT / f"osum_zh_results_s{seed}__osumzh.json"


# ---------------------------------------------------------------------------
# stage: analyze (mirrors run_wsb_zh_firered.stage_analyze)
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
    lines = [f"# OSUM ZH ({BASIS_ID}) summary (mean+-std over seeds)", ""]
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
    lines += ["", f"Basis: {BASIS_ID} -- frozen OSUM, greedy, "
              f"max_new_tokens={MAX_NEW_TOKENS}, rep={REP_PENALTY}, "
              f"batch pinned in cache tags; gate protocol = run_v2_zh "
              f"verbatim (backbone-agnostic scores); shared zh_lang metric "
              f"boundary. Versatility evidence only -- NOT the §F F.1b "
              f"main table (firered-canonical per track directive)."]
    md = "\n".join(lines)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = (OUT_ROOT / "osum_zh_summary.json").with_suffix(".tmp")
    tmp.write_text(json.dumps({"meta": {"seeds": list(args.seeds),
                                        "basis_id": BASIS_ID},
                               "summary": summary},
                              ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(OUT_ROOT / "osum_zh_summary.json")
    (OUT_ROOT / "osum_zh_summary.md").write_text(md, encoding="utf-8")
    log(f"[analyze] written -> {OUT_ROOT}/osum_zh_summary.{{json,md}}")
    print(md)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="all",
                    choices=("smoke", "eval", "analyze", "all"))
    ap.add_argument("--seeds", default=",".join(str(s)
                                                for s in SEEDS_DEFAULT))
    ap.add_argument("--n-sweep", default=",".join(str(n)
                                                  for n in N_SWEEP_DEFAULT))
    ap.add_argument("--arms", default="",
                    help="comma-separated subset of " + ",".join(
                        ARMS_DEFAULT) + " (default: all)")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--alphas", default="",
                    help="comma-separated sweep alphas (keys _a{alpha})")
    ap.add_argument("--batch", type=int, default=BATCH_DEFAULT)
    ap.add_argument("--limit-harness", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",") if s]
    args.n_sweep = [int(s) for s in args.n_sweep.split(",") if s]
    args.arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    args.alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    unknown = [a for a in args.arms if a not in ARMS_DEFAULT]
    if unknown:
        ap.error(f"unknown arms: {unknown} (valid: {ARMS_DEFAULT})")
    if args.batch < 1:
        ap.error("--batch must be >= 1")
    return args


def main() -> int:
    args = _parse_args()
    if args.stage == "all":
        rc = stage_smoke(args)
        if rc == 0:
            rc = stage_eval(args)
        if rc == 0:
            rc = stage_analyze(args)
        return rc
    return {"smoke": stage_smoke, "eval": stage_eval,
            "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())