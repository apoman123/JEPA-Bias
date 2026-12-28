"""WS3 S3.3 -- bilingual v2 core experiment: Simplified-Chinese (AISHELL-1) side.

Zh mirror of ``run_v2_core.py`` under the SAME protocol (same arms, seeds,
calibration discipline, decision rules, injection logic, fusion path):

    bias list B_i (true word + N-1 seeded distractors)
      -> candidate scoring (CAR coverage sliding-window max; Mode-A disc head)
      -> gate decides the injected subset
      -> plug-in logits fusion into frozen Whisper-large-v3 (alpha_gate)
      -> transcription -> precision/false-accept evaluation

Language deltas vs EN (all documented in docs/WS3_BILINGUAL_DATA_PREP.md):

- vocab/g2p/tokenizer: ``vocab_zh_nm.json`` + ``zh_lang`` (pypinyin TONE3
  syllables; character-level tokens; AISHELL transcripts are space-
  separated and are stripped before CER);
- windows: ``ZH_MS_PER_SYLLABLE`` (disc head) and ``ZH_FRAMES_PER_SYLLABLE``
  (CAR) replace the EN phoneme-scale priors (calibrated on the rendered
  TTS pool, median 265 ms/char);
- metrics: CER replaces WER (``zh_cer``/``zh_b_cer``/``zh_u_cer`` with
  span-based bias attribution; substring hotword recall; Zhao-style
  per-item anti false-accept);
- calibration is computed natively (EN reuses the pivot s3 caches; zh has
  no pivot history) with identical split shapes: single-candidate
  pivot_cal (seed_base=501), per-N (901+n), hybrid 21-candidate (901);
- no pivot hypothesis reuse (zh decodes every arm fresh).

Protocol helpers (injection_lists, utt-max, bootstrap, gate summaries) are
imported from ``run_v2_core`` -- committed-stable names only; WS3 does not
modify that file (it carries WS2 WIP in the shared tree).

ZH utt-gate fix (2026-12-26): the utt-level deployment threshold now resolves
through ``_utt_deploy_threshold`` -- strict target-FPR when feasible, else the
documented ceiling-aware rank fallback (``jepa_bias.eval.recalibration``).
Before the fix, the ZH utt_n100 calibration split's ceiling tie mass (9/400
negatives at the 1.0 disc-probability ceiling = 2.25% > 1% deploy target) made
the strict rule infeasible; it returned the inert ``max+1`` sentinel, so
``jepa_utt_gate`` fired on NOTHING (gate_tpr_true 0.0, recall == no_gate) while
EN N=100 (0 negatives at the ceiling) and the ZH word gate (isotonic
probability-space threshold) were unaffected.

Outputs land in ``outputs/experiments/v2_ws3_bilingual/`` (tag ``v2zh``),
including the EN-vs-zh ``bilingual_comparison`` table (``--stage compare``).

Usage (server, GPU1 only):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_v2_zh.py --stage all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import pivot_protocol as pp
import run_pivot_e2e as rpe
import scoring
import zh_lang
from common import DATA_DIR, OUT_DIR, log
from run_e2e import make_nm_map
from run_v2_core import (
    ALPHA_GATE_DEFAULT,
    ARMS,
    BOOT_N,
    CAL_N_ITEMS,
    CONTRASTS,
    DEPLOY_FPR,
    GATED_ARMS,
    HYBRID_N_CAND,
    HYBRID_N_DISTRACT,
    HYBRID_SEED,
    K_GRID,
    SEEDS_DEFAULT,
    SUBSETS,
    UTT_CAL_NS,
    _gate_summary,
    _pooled_wer_boot_split,
    _reliability_bins,
    _utt_rows,
    _write_gate_csv,
    injection_lists,
    load_json,
    paired_bootstrap_ci,
    retrieval_recall_at_k,
    save_json,
    subset_for,
)
from train_verifier_zh import build_zh_vocab
from whisper_asr import WhisperASR

from jepa_bias.data.hotwords import distractor_sampling
from jepa_bias.eval.e2e_eval import edit_distance
from jepa_bias.eval.recalibration import rank_threshold, strict_feasibility
from jepa_bias.models.calibrator import CalibratedGate, GateConfig, IsotonicCalibrator
from jepa_bias.training.train_verifier import VerifierConfig, load_checkpoint
from zh_lang import ZH_FRAMES_PER_SYLLABLE, ZH_MS_PER_SYLLABLE

V2_ZH_DIR = OUT_DIR / "v2_ws3_bilingual"
VOCAB_ZH_NM = DATA_DIR / "vocab" / "vocab_zh_nm.json"
INSERTED_ZH = DATA_DIR / "inserted_zh"
TTS_CACHE_ZH = DATA_DIR / "tts_cache_zh"
PIPER_MODELS = DATA_DIR / "piper_models"
CAR_TEMPLATES_ZH = DATA_DIR / "car_templates_zh_seq.npz"
EN_V2_DIR = OUT_DIR / "v2_core"

# Same voice mix as build_experiment_data_zh (4 train + 1 hold-out).
VOICES_TRAIN_ZH = [
    "piper:zh_CN-huayan-medium",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunyangNeural",
]

KEY_METRICS_ZH = (
    "hotword_recall", "hotword_f1", "occurrence_ker", "b_cer", "u_cer",
    "pos_background_cer",
    "anti_false_accept", "anti_background_cer", "overall_cer",
    "gate_tpr_true", "gate_fpr_cand_pos", "gate_fpr_cand_anti",
    "gate_any_fa_anti",
)


def _cache_path(name: str) -> Path:
    """Return the zh cache file path for a name (under V2_ZH_DIR/cache)."""
    (V2_ZH_DIR / "cache").mkdir(parents=True, exist_ok=True)
    return V2_ZH_DIR / "cache" / name


def _checkpoint_stem(ctx: dict) -> str:
    """Checkpoint directory stem identifying the model behind a cache blob."""
    ckpt_dir = ctx.get("ckpt_dir")
    return Path(ckpt_dir).name if ckpt_dir else "unknown"


def _cache_provenance(ctx: dict) -> str:
    """Tag + checkpoint-stem suffix for model-dependent cache keys (F1)."""
    return f"__{ctx.get('tag', 'v2zh')}__{_checkpoint_stem(ctx)}"


def cal_single_cache_name(ctx: dict) -> str:
    """Tag/checkpoint-keyed name for the single-candidate calibration cache."""
    return f"cal_scores_zh_n{len(ctx['cal_items'])}{_cache_provenance(ctx)}.json"


def hybrid_cache_name(ctx: dict) -> str:
    """Tag/checkpoint-keyed name for the hybrid calibration cache."""
    return (f"hybrid_zh_n{HYBRID_N_DISTRACT}_s{HYBRID_SEED}"
            f"_cal{len(ctx['cal_items'])}{_cache_provenance(ctx)}.json")


def _verify_cache_provenance(blob: dict, ctx: dict, path: Path,
                             *, strict: bool) -> None:
    """Assert a cache blob was scored by this ctx's tag/checkpoint (F1).

    When ``strict`` (model not loaded, e.g. ``need_model=False`` stages),
    provenance fields are mandatory; otherwise a present-but-mismatched
    field still fails, while legacy blobs without fields are accepted only
    because a loaded model can re-score on a miss.
    """
    if not isinstance(blob, dict):
        raise RuntimeError(f"cache provenance check: non-dict blob at {path}")
    tag = blob.get("tag")
    checkpoint = blob.get("checkpoint")
    if tag is None or checkpoint is None:
        if strict:
            raise RuntimeError(
                f"cache provenance unverified (no tag/checkpoint fields): {path}")
        return
    if tag != ctx.get("tag") or checkpoint != _checkpoint_stem(ctx):
        raise RuntimeError(
            f"cache provenance mismatch at {path}: blob tag={tag!r} "
            f"checkpoint={checkpoint!r}, ctx tag={ctx.get('tag')!r} "
            f"checkpoint={_checkpoint_stem(ctx)!r}")


# ---------------------------------------------------------------------------
# shared context
# ---------------------------------------------------------------------------

def build_ctx_zh(args: argparse.Namespace, need_model: bool = True,
                 need_asr: bool = True) -> dict:
    """Load every shared zh asset (models, data, references).

    Args:
        args: Parsed CLI args (checkpoint_dir, limit_pos, limit_anti).
        need_model: Load the zh verifier (disc-head) model.
        need_asr: Load frozen Whisper.

    Returns:
        Context dict shared by the stage functions (EN-schema + pos_spans).

    Raises:
        RuntimeError: When a required checkpoint file is missing.
    """
    import car_baseline

    device, gpu_name = common.get_device()
    V2_ZH_DIR.mkdir(parents=True, exist_ok=True)
    log(f"device: {gpu_name}")
    vocab = common.read_json(VOCAB_ZH_NM)
    g2p = zh_lang.zh_g2p
    phoneme_vocab, char_vocab = build_zh_vocab(vocab)

    pos_waves, pos_items = scoring.load_set("e2e_pos", root=INSERTED_ZH)
    anti_waves, anti_items = scoring.load_set("e2e_anti", root=INSERTED_ZH)
    if args.limit_pos:
        pos_waves, pos_items = pos_waves[: args.limit_pos], pos_items[: args.limit_pos]
    if args.limit_anti:
        anti_waves, anti_items = anti_waves[: args.limit_anti], anti_items[: args.limit_anti]
    log(f"zh e2e sets: pos={len(pos_items)} anti={len(anti_items)}")

    # Corrected references WITH bias spans (zh b/u-CER attribution needs the
    # hotword character positions; EN carries token-set membership instead).
    with open(DATA_DIR / "segments" / "aishell_test.json", encoding="utf-8") as f:
        seg_metas = json.load(f)
    seg_durations = {str(m["id"]): float(m.get("duration_s", 0.0)) for m in seg_metas}
    pos_ref_spans = [
        zh_lang.build_spoken_reference_zh(it, seg_durations,
                                          audio_dur_s=float(len(w)) / 16000.0)
        for it, w in zip(pos_items, pos_waves)
    ]
    pos_refs = [ref for ref, _spans in pos_ref_spans]
    pos_spans = [spans for _ref, spans in pos_ref_spans]
    anti_refs = [zh_lang.tokenize_zh(it["text"]) for it in anti_items]

    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir \
        else OUT_DIR / "verifier_zh_p1"
    model = None
    if need_model:
        if not (ckpt_dir / "checkpoint.pt").exists():
            raise RuntimeError(f"zh verifier checkpoint missing: {ckpt_dir}")
        vcfg = VerifierConfig.from_dict(
            common.read_json(ckpt_dir / "history.json")["config"])
        vcfg.n_phonemes = len(phoneme_vocab)
        vcfg.n_chars = len(char_vocab)
        model = load_checkpoint(ckpt_dir / "checkpoint.pt", vcfg, device=device)
        model.eval()
        log(f"zh verifier checkpoint: {ckpt_dir}")
    frontend = scoring.make_frontend()
    templates = car_baseline.build_templates_seq(
        sorted(set(vocab["core"]) | set(vocab["distractors"])),
        voices=VOICES_TRAIN_ZH,
        frontend=frontend,
        cache_path=CAR_TEMPLATES_ZH,
        cache_root=TTS_CACHE_ZH,
        models_dir=PIPER_MODELS,
    )
    asr = None
    if need_asr:
        asr = WhisperASR(common.REPO_ROOT / "models" / "whisper-large-v3",
                         device=device)

    gate_waves, gate_items = scoring.load_set("gate", root=INSERTED_ZH)
    cal_waves, cal_items = scoring.load_set("pivot_cal", root=INSERTED_ZH)
    nm_cal = make_nm_map(vocab, [[it["word"]] for it in gate_items + cal_items])

    return {
        "device": device, "gpu_name": gpu_name, "lang": "zh",
        "vocab": vocab, "g2p": g2p,
        "phoneme_vocab": phoneme_vocab, "char_vocab": char_vocab,
        "pos_waves": pos_waves, "pos_items": pos_items,
        "anti_waves": anti_waves, "anti_items": anti_items,
        "pos_refs": pos_refs, "pos_spans": pos_spans, "anti_refs": anti_refs,
        "model": model, "frontend": frontend, "templates": templates,
        "asr": asr, "ckpt_dir": str(ckpt_dir), "tag": args.tag,
        "gate_waves": gate_waves, "gate_items": gate_items,
        "cal_waves": cal_waves, "cal_items": cal_items, "nm_cal": nm_cal,
    }


# ---------------------------------------------------------------------------
# bias lists (zh mirror of run_e2e.build_bias_lists + v2 nm fix-up)
# ---------------------------------------------------------------------------

def build_bias_lists_zh(items: list[dict], vocab: dict, n_bias: int,
                        seed: int) -> list[list[str]]:
    """Per-utterance zh bias lists: true word first, then seeded distractors.

    Words occurring in the utterance reference (character-sequence substring
    of the space-stripped transcript) are excluded from the distractor draw
    -- the zh analog of EN token-set membership. Seed structure mirrors EN
    exactly (``seed + 1000 * i`` per item, ``rng.integers(1 << 30)`` draw).

    Args:
        items: e2e item metas (``text`` / ``word``).
        vocab: Vocab dict (core + distractors).
        n_bias: Target bias-list size.
        seed: Sampling seed.

    Returns:
        Per-item bias word lists (size <= n_bias).
    """
    pool = vocab["core"] + vocab["distractors"]
    out = []
    for i, it in enumerate(items):
        present = set(zh_lang.bias_words_in_text(it.get("text", ""), pool))
        candidates = [w for w in pool if w not in present]
        true_word = it.get("word")
        rng = np.random.default_rng(seed + 1000 * i)
        if true_word and true_word not in present:
            extra = distractor_sampling(
                candidates, max(0, n_bias - 1), exclude={true_word},
                seed=int(rng.integers(1 << 30)),
            )
            out.append([true_word] + extra)
        else:
            extra = distractor_sampling(
                candidates, n_bias, seed=int(rng.integers(1 << 30)))
            out.append(extra)
    return out


def bias_lists_for_zh(seed: int, n_bias: int, ctx: dict) -> tuple[list, list, dict]:
    """Build the per-item bias lists + nm_map exactly as the v2 protocol.

    Args:
        seed: Run seed (bias-list sampling).
        n_bias: Bias-list size N.
        ctx: Shared context (vocab / pos_items / anti_items).

    Returns:
        Tuple (bias_pos, bias_anti, nm_map) with the s3 near-miss fix-up.

    Raises:
        ValueError: When N exceeds the zh bias pool (2500 words).
    """
    vocab = ctx["vocab"]
    pool_size = len(vocab["core"]) + len(vocab["distractors"])
    if n_bias > pool_size:
        raise ValueError(f"n_bias={n_bias} exceeds zh pool {pool_size}")
    bias_pos = build_bias_lists_zh(ctx["pos_items"], vocab, n_bias, seed=seed)
    bias_anti = build_bias_lists_zh(ctx["anti_items"], vocab, n_bias,
                                    seed=seed + 7919)
    nm_map = make_nm_map(vocab, bias_pos + bias_anti)
    # s3 near-miss fix-up (set-accelerated, identical to run_v2_core):
    # a decoy that is itself a candidate gets replaced by a distractor.
    distractors = vocab["distractors"]
    for bl in bias_pos + bias_anti:
        bl_set = set(bl)
        for w in bl:
            if nm_map.get(w) in bl_set:
                alt = next((d for d in distractors if d != w and d not in bl_set), w)
                nm_map[w] = alt
    return bias_pos, bias_anti, nm_map


# ---------------------------------------------------------------------------
# gate scoring (e2e sets; computed fresh -- zh has no pivot cache)
# ---------------------------------------------------------------------------

def get_e2e_scores_zh(seed: int, n_bias: int, set_name: str,
                      ctx: dict) -> tuple[list, list]:
    """Load (or compute+cache) per-candidate disc/CAR scores for one zh set.

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        set_name: "pos" or "anti".
        ctx: Shared context (model / frontend / templates / waves).

    Returns:
        Tuple (disc_rows, car_rows) of per-item score arrays aligned with
        the (subsetted) bias lists.
    """
    tag = ctx.get("tag", "v2zh")
    path = _cache_path(f"e2e_scores_zh_s{seed}_n{n_bias}__{tag}_{set_name}.json")
    if path.exists():
        blob = load_json(path)
        return ([np.asarray(x) for x in blob["disc"]],
                [np.asarray(x) for x in blob["car"]])
    n_ref = len(ctx["pos_waves"]) if set_name == "pos" else len(ctx["anti_waves"])
    k_pos, k_anti = subset_for(n_bias, n_ref, n_ref)
    k = k_pos if set_name == "pos" else k_anti
    waves = (ctx["pos_waves"] if set_name == "pos" else ctx["anti_waves"])[:k]
    bias_pos, bias_anti, nm_map = bias_lists_for_zh(seed, n_bias, ctx)
    lists = (bias_pos if set_name == "pos" else bias_anti)[:k]
    log(f"zh N={n_bias} seed={seed}: scoring {set_name} "
        f"({len(waves)} items x ~{len(lists[0]) if lists else 0} cands)...")
    disc, ra = rpe.score_words_sliding(
        ctx["model"], waves, lists, nm_map, ctx["frontend"],
        ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"], seed_base=seed + 31,
        ms_per_phoneme=ZH_MS_PER_SYLLABLE,
    )
    car = rpe.car_scores_sliding(
        waves, lists, ctx["templates"], ctx["frontend"], ctx["g2p"],
        frames_per_unit=ZH_FRAMES_PER_SYLLABLE,
    )
    save_json(path, {"disc": [x.tolist() for x in disc],
                     "ra": [x.tolist() for x in ra],
                     "car": [x.tolist() for x in car]})
    log(f"zh N={n_bias} seed={seed}: {set_name} gate scores cached")
    return disc, car


# ---------------------------------------------------------------------------
# calibration splits (zh-native: single-candidate + per-N + hybrid)
# ---------------------------------------------------------------------------

def build_cal_candidate_lists_zh(vocab: dict, cal_items: list, n_cand: int,
                                 exclude_words: set | None = None,
                                 seed: int = HYBRID_SEED) -> list:
    """Build per-calibration-item candidate lists (query + n_cand-1 distractors).

    Mirrors ``run_v2_core.build_cal_candidate_lists`` with zh substring
    reference exclusion (word-list isolation hard clause: no e2e-block word
    may appear in a calibration candidate list).

    Args:
        vocab: Vocab dict (core + distractor pools).
        cal_items: Calibration item metas (with ``text`` / ``word``).
        n_cand: Candidate list size per item.
        exclude_words: Words that must never enter a calibration list.
        seed: Base RNG seed.

    Returns:
        List of per-item candidate word lists (query word first).
    """
    exclude_words = exclude_words or set()
    pool = list(vocab["core"]) + list(vocab["distractors"])
    rng = np.random.default_rng(seed)
    out: list = []
    for it in cal_items:
        present = set(zh_lang.bias_words_in_text(it.get("text", ""), pool))
        word = it["word"]
        candidates = [w for w in pool
                      if w not in present and w != word and w not in exclude_words]
        extra = distractor_sampling(
            candidates, max(0, n_cand - 1), exclude={word},
            seed=int(rng.integers(1 << 30)),
        )
        out.append([word] + extra)
    return out


def cal_single_zh(ctx: dict) -> dict:
    """Score the pivot_cal split with single-candidate lists (N=0 utt split).

    Mirrors the EN pivot ``cal_scores_v1_n800`` pass (disc seed_base=501):
    one query candidate per calibration item, disc head + CAR.

    Args:
        ctx: Shared context.

    Returns:
        Dict with ``classes``, ``c_disc``, ``c_car`` (cached on disk).
    """
    path = _cache_path(cal_single_cache_name(ctx))
    if path.exists():
        blob = load_json(path)
        _verify_cache_provenance(blob, ctx, path, strict=ctx.get("model") is None)
        return blob
    if ctx.get("model") is None:
        raise RuntimeError("calibration cache missing and no model loaded")
    cal_words = [[it["word"]] for it in ctx["cal_items"]]
    log(f"zh cal single-candidate: scoring {len(cal_words)} items...")
    disc, _ra = rpe.score_words_sliding(
        ctx["model"], ctx["cal_waves"], cal_words, ctx["nm_cal"],
        ctx["frontend"], ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
        seed_base=501, ms_per_phoneme=ZH_MS_PER_SYLLABLE,
    )
    car = rpe.car_scores_sliding(
        ctx["cal_waves"], cal_words, ctx["templates"], ctx["frontend"],
        ctx["g2p"], frames_per_unit=ZH_FRAMES_PER_SYLLABLE,
    )
    blob = {
        "classes": [it["class"] for it in ctx["cal_items"]],
        "c_disc": [float(x[0]) for x in disc],
        "c_car": [float(x[0]) for x in car],
        "tag": ctx.get("tag"), "checkpoint": _checkpoint_stem(ctx),
    }
    save_json(path, blob)
    log(f"zh cal single-candidate: cached -> {path.name}")
    return blob


def cal_subset_indices_zh(cal_items: list, n_present: int, n_absent: int) -> list:
    """Deterministic indices slicing n_present present + n_absent absent items.

    Args:
        cal_items: Calibration item metas (with ``class``).
        n_present: Present items to keep.
        n_absent: Absent items to keep.

    Returns:
        Sorted list of item indices into ``cal_items``.
    """
    pres = [i for i, it in enumerate(cal_items) if it["class"] == "present"][:n_present]
    abs_ = [i for i, it in enumerate(cal_items) if it["class"] == "absent"][:n_absent]
    return sorted(pres + abs_)


def score_calibration_zh(ctx: dict, n_cand: int) -> dict:
    """Score (or load cached) disc+CAR candidate scores for one calibration N.

    Mirrors ``run_v2_core.score_calibration_at_n`` (disc seed_base=901+n,
    e2e-hotword exclusion, HYBRID_SEED distractor stream).

    Args:
        ctx: Shared context.
        n_cand: Candidate list size per item.

    Returns:
        Dict with ``n_cand``, ``classes``, ``cand_words``, ``disc``, ``car``.

    Raises:
        RuntimeError: When the model is needed but not loaded and no cache hit.
    """
    path = _cache_path(f"cal_scores_zh_n{n_cand}__{ctx.get('tag', 'v2zh')}.json")
    if path.exists():
        return load_json(path)
    if ctx.get("model") is None:
        raise RuntimeError(f"calibration cache missing for N={n_cand} and no model")
    n_pres, n_abs = CAL_N_ITEMS.get(n_cand, (400, 400))
    idx = cal_subset_indices_zh(ctx["cal_items"], n_pres, n_abs)
    items = [ctx["cal_items"][i] for i in idx]
    waves = [ctx["cal_waves"][i] for i in idx]
    e2e_hotwords = {str(it.get("word")) for it in ctx["pos_items"] if it.get("word")}
    cand_words = build_cal_candidate_lists_zh(ctx["vocab"], items, n_cand,
                                              exclude_words=e2e_hotwords)
    log(f"zh calibration N={n_cand}: scoring {len(items)} items x {n_cand} cands...")
    disc, _ra = rpe.score_words_sliding(
        ctx["model"], waves, cand_words, ctx["nm_cal"], ctx["frontend"],
        ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
        seed_base=901 + n_cand, ms_per_phoneme=ZH_MS_PER_SYLLABLE,
    )
    car = rpe.car_scores_sliding(
        waves, cand_words, ctx["templates"], ctx["frontend"], ctx["g2p"],
        frames_per_unit=ZH_FRAMES_PER_SYLLABLE,
    )
    blob = {
        "n_cand": n_cand,
        "classes": [it["class"] for it in items],
        "cand_words": cand_words,
        "disc": [x.tolist() for x in disc],
        "car": [x.tolist() for x in car],
    }
    save_json(path, blob)
    log(f"zh calibration N={n_cand}: cached -> {path.name}")
    return blob


def hybrid_zh(ctx: dict) -> dict:
    """Build/load the 21-candidate hybrid calibration blob (word-level gates).

    Mirrors the pivot ``tune_hybrid`` candidate construction (query + 20
    distractors drawn from ``vocab["distractors"]`` only, reference words
    excluded by substring, HYBRID_SEED stream, disc seed_base=901) plus the
    CAR pass on the identical lists (condition alignment for the word gates).

    Args:
        ctx: Shared context.

    Returns:
        Dict with ``cand_words``, ``disc``, ``car``, ``classes``.

    Raises:
        RuntimeError: When the model is needed but not loaded and no cache hit.
    """
    path = _cache_path(hybrid_cache_name(ctx))
    if path.exists():
        blob = load_json(path)
        _verify_cache_provenance(blob, ctx, path, strict=ctx.get("model") is None)
        return blob
    if ctx.get("model") is None:
        raise RuntimeError(f"hybrid cache missing: {path} and no model loaded")
    vocab = ctx["vocab"]
    rng = np.random.default_rng(HYBRID_SEED)
    cand_words: list[list[str]] = []
    for it in ctx["cal_items"]:
        present = set(zh_lang.bias_words_in_text(
            it.get("text", ""), vocab["distractors"]))
        word = it["word"]
        candidates = [w for w in vocab["distractors"]
                      if w not in present and w != word]
        extra = distractor_sampling(
            candidates, HYBRID_N_DISTRACT, exclude={word},
            seed=int(rng.integers(1 << 30)),
        )
        cand_words.append([word] + extra)
    log(f"zh hybrid: scoring {len(cand_words)} x {HYBRID_N_CAND} cands...")
    disc, _ra = rpe.score_words_sliding(
        ctx["model"], ctx["cal_waves"], cand_words, ctx["nm_cal"],
        ctx["frontend"], ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
        seed_base=901, ms_per_phoneme=ZH_MS_PER_SYLLABLE,
    )
    car = rpe.car_scores_sliding(
        ctx["cal_waves"], cand_words, ctx["templates"], ctx["frontend"],
        ctx["g2p"], frames_per_unit=ZH_FRAMES_PER_SYLLABLE,
    )
    blob = {
        "cand_words": cand_words,
        "disc": [x.tolist() for x in disc],
        "car": [x.tolist() for x in car],
        "classes": [it["class"] for it in ctx["cal_items"]],
        "tag": ctx.get("tag"), "checkpoint": _checkpoint_stem(ctx),
    }
    save_json(path, blob)
    log(f"zh hybrid: cached -> {path.name}")
    return blob


def fit_all_gates_zh(ctx: dict, target_fprs: tuple, ns: tuple = UTT_CAL_NS) -> dict:
    """Fit every gate's calibration on the zh calibration blobs.

    Mirrors ``run_v2_core.fit_all_gates``: word-level gates on the
    21-candidate hybrid split (query positive on present items, distractors
    always negative); utterance-level gates per-N on pivot_cal slices
    carrying the deployment candidate count (N=0 = single-candidate split).

    Args:
        ctx: Shared context.
        target_fprs: Target FPRs to report operating points for.
        ns: Utterance-level calibration counts to fit.

    Returns:
        Dict mapping gate names to JSON-serializable summaries; in-memory
        calibrators live under the ``_fit`` key.
    """
    hyb = hybrid_zh(ctx)
    classes = hyb["classes"]
    lab_word = np.asarray([
        (1 if classes[i] == "present" else 0) if j == 0 else 0
        for i in range(len(hyb["disc"])) for j in range(len(hyb["disc"][i]))
    ])
    gates: dict = {"_fit": {}}
    for name, which in (("jepa_word", "disc"), ("car_word", "car")):
        s = np.asarray([v for row in hyb[which] for v in row])
        fit = rpe.fit_calibration(s, lab_word, list(target_fprs))
        gates[name] = {k: v for k, v in fit.items() if "calibrator" not in k}
        gates[name]["reliability"] = _reliability_bins(fit["calibrator_iso"], s, lab_word)
        gates["_fit"][name] = fit

    # CAR word-gate deployment threshold: target-FPR quantile of the SAME
    # hybrid 21-candidate negative pool (condition alignment, EN mirror).
    single = cal_single_zh(ctx)
    c_car = np.asarray(single["c_car"])
    labels0 = np.asarray([1 if c == "present" else 0 for c in single["classes"]])
    gates["car_word"]["deploy_threshold_raw_pivot_cal_diag"] = {
        str(a): float(np.quantile(c_car[labels0 == 0], 1.0 - a)) for a in target_fprs
    }
    car_neg = np.asarray([
        v for i, row in enumerate(hyb["car"]) for j, v in enumerate(row)
        if not (classes[i] == "present" and j == 0)
    ])
    gates["car_word"]["deploy_threshold_raw"] = {
        str(a): float(np.quantile(car_neg, 1.0 - a)) for a in target_fprs
    }

    for n_cand in ns:
        if n_cand == 0:
            rows_disc = [np.asarray([v]) for v in np.asarray(single["c_disc"])]
            rows_car = [np.asarray([v]) for v in c_car]
            labels = labels0
        else:
            blob = score_calibration_zh(ctx, n_cand)
            rows_disc = [np.asarray(r) for r in blob["disc"]]
            rows_car = [np.asarray(r) for r in blob["car"]]
            labels = np.asarray([1 if c == "present" else 0 for c in blob["classes"]])
        utt_disc = _utt_rows(rows_disc)
        utt_car = _utt_rows(rows_car)
        fin_d = np.isfinite(utt_disc)
        fin_c = np.isfinite(utt_car)
        fit_d = rpe.fit_calibration(utt_disc[fin_d], labels[fin_d], list(target_fprs))
        fit_c = rpe.fit_calibration(utt_car[fin_c], labels[fin_c], list(target_fprs))
        key = f"utt_n{n_cand}"
        gates[key] = {
            "jepa": {k: v for k, v in fit_d.items() if "calibrator" not in k},
            "car": {k: v for k, v in fit_c.items() if "calibrator" not in k},
            "jepa_reliability": _reliability_bins(
                fit_d["calibrator_iso"], utt_disc[fin_d], labels[fin_d]),
        }
        gates["_fit"][key] = {"jepa": fit_d, "car": fit_c,
                              "_rows_disc": rows_disc, "_rows_car": rows_car,
                              "_labels": labels}
    return gates


def _utt_deploy_threshold(stat: np.ndarray, labels: np.ndarray,
                          deploy_fpr: float) -> tuple[float, dict]:
    """Resolve the deployment threshold for one utt-level calibration split.

    Strict rule (:func:`pivot_protocol.threshold_at_fpr`: smallest unique-score
    threshold with calibration FPR <= target) whenever it is feasible. When
    the tie mass at the score ceiling exceeds the target (disc-head
    saturation pins negatives at the 1.0 ceiling -- ZH utt_n100: 9/400
    negatives at 1.0 = 2.25% > 1%), NO threshold is feasible and the strict
    rule returns the inert sentinel ``max+1``: the gate then fires on nothing
    and the arm's output collapses onto no_gate (the WS3 ZH bug). Fall back
    to the documented ceiling-aware rank rule
    (:func:`jepa_bias.eval.recalibration.rank_threshold`, Phase-4 discipline):
    threshold at the ``k = ceil(target*n_neg)``-th highest calibration
    negative; ties fire together, so the achieved FPR can exceed the target
    and the overshoot is reported, never hidden.

    Args:
        stat: Finite utt-max statistics of the calibration split.
        labels: 0/1 labels aligned with stat (1 = present).
        deploy_fpr: Deployment target false-accept rate.

    Returns:
        Tuple (threshold, meta); meta records the rule used plus achieved
        calibration tpr/fpr and (for the rank fallback) k / tie mass /
        overshoot, for artifact reporting.
    """
    feas = strict_feasibility(stat, labels, deploy_fpr)
    if feas["strict_feasible"]:
        t, tpr, fpr = pp.threshold_at_fpr(stat, labels, deploy_fpr)
        return float(t), {"rule": "strict", "threshold": float(t),
                          "tpr": float(tpr), "fpr": float(fpr),
                          "target_fpr": float(deploy_fpr), "overshoot": None}
    rk = rank_threshold(stat, labels, deploy_fpr)
    if rk["threshold"] is None:  # degenerate split (no negatives/positives)
        t, tpr, fpr = pp.threshold_at_fpr(stat, labels, deploy_fpr)
        return float(t), {"rule": "strict_degenerate", "threshold": float(t),
                          "tpr": float(tpr), "fpr": float(fpr),
                          "target_fpr": float(deploy_fpr), "overshoot": None}
    t = float(rk["threshold"])
    log(f"utt gate: strict target-FPR rule infeasible at {deploy_fpr} "
        f"(ceiling tie mass {feas['tie_mass_frac']:.4f} > target; "
        f"{feas['negatives_at_ceiling']} negatives at the ceiling); "
        f"rank fallback thr={t:.8f} cal_tpr={rk['tpr']:.4f} "
        f"cal_fpr={rk['fpr_achieved']:.4f} overshoot={rk['overshoot']:+.4f} "
        f"(reported as-is)")
    return t, {"rule": "rank", "threshold": t, "tpr": float(rk["tpr"]),
               "fpr": float(rk["fpr_achieved"]),
               "target_fpr": float(deploy_fpr), "k": rk["k"],
               "overshoot": float(rk["overshoot"]),
               "tie_mass_frac": feas["tie_mass_frac"]}


def compute_gate_thresholds_zh(ctx: dict, deploy_fpr: float = DEPLOY_FPR,
                               ns: tuple = UTT_CAL_NS) -> dict:
    """Resolve every arm's deployment threshold from the zh calibration blobs.

    Mirrors ``run_v2_core.compute_gate_thresholds``: utterance-level
    thresholds in raw-score space at the per-N calibration split (exact FPR
    control); word-level JEPA threshold = fitted CalibratedGate probability
    threshold (P(present) semantics); CAR word threshold = hybrid-negative
    target-FPR quantile.

    WS3 fix (2026-12-26): utt thresholds resolve through
    :func:`_utt_deploy_threshold` -- the strict target-FPR rule whenever it
    is feasible (bit-identical to ``pivot_protocol.threshold_at_fpr``), with
    the documented ceiling-aware rank fallback
    (``jepa_bias.eval.recalibration.rank_threshold``, Phase-4 discipline)
    when the disc-head ceiling tie mass exceeds the target and the strict
    rule would return the inert ``max+1`` sentinel (the ZH utt_n100 bug:
    9/400 negatives at 1.0 = 2.25% > 1% -> gate fired on nothing).

    Args:
        ctx: Shared context (cal_items for the single-candidate split size).
        deploy_fpr: Deployment target false-accept rate.
        ns: Utterance-level calibration counts to resolve.

    Returns:
        Dict with ``car_word``, ``utt`` ((gate, n) -> raw threshold) and
        ``jepa_word_gate`` (fitted CalibratedGate).

    Raises:
        RuntimeError: When a calibration cache is missing.
    """
    tag = ctx["tag"]
    single_path = _cache_path(cal_single_cache_name(ctx))
    if not single_path.exists():
        raise RuntimeError(f"single-candidate calibration cache missing: "
                           f"{single_path}")
    single = load_json(single_path)
    _verify_cache_provenance(single, ctx, single_path,
                             strict=ctx.get("model") is None)
    c_car = np.asarray(single["c_car"])
    labels0 = np.asarray([1 if c == "present" else 0 for c in single["classes"]])
    if len(labels0) != len(c_car):
        raise RuntimeError("pivot_cal class/meta length mismatch")
    hyb_path = _cache_path(hybrid_cache_name(ctx))
    hyb = load_json(hyb_path)
    _verify_cache_provenance(hyb, ctx, hyb_path,
                             strict=ctx.get("model") is None)
    classes = hyb["classes"]
    if len(classes) != len(hyb["disc"]):
        raise RuntimeError("hybrid class length mismatch")
    car_hyb_neg = np.asarray([
        v for i, row in enumerate(hyb["car"]) for j, v in enumerate(row)
        if not (classes[i] == "present" and j == 0)
    ])
    thr = {"car_word": {}, "utt": {}, "jepa_word_gate": None}
    for a in (deploy_fpr, 0.05):
        thr["car_word"][str(a)] = float(np.quantile(car_hyb_neg, 1.0 - a))
    for gate in ("car", "jepa"):
        for n_cand in ns:
            if n_cand == 0:
                rows = [np.asarray([v]) for v in
                        (single["c_car"] if gate == "car" else single["c_disc"])]
                labels = labels0
            else:
                path = _cache_path(f"cal_scores_zh_n{n_cand}__{tag}.json")
                if not path.exists():
                    raise RuntimeError(f"per-N calibration cache missing: {path}")
                blob = load_json(path)
                rows = [np.asarray(r) for r in (blob["car"] if gate == "car"
                                                else blob["disc"])]
                labels = np.asarray([1 if c == "present" else 0
                                     for c in blob["classes"]])
            stat = _utt_rows(rows)
            fin = np.isfinite(stat)
            t, _meta = _utt_deploy_threshold(stat[fin], labels[fin], deploy_fpr)
            thr["utt"][(gate, n_cand)] = float(t)
    # word-level JEPA: CalibratedGate fit on the hybrid candidate-level scores
    lab_word = np.asarray([
        (1 if classes[i] == "present" else 0) if j == 0 else 0
        for i in range(len(hyb["disc"])) for j in range(len(hyb["disc"][i]))
    ])
    s_word = np.asarray([v for row in hyb["disc"] for v in row])
    word_gate = CalibratedGate(
        calibrator=IsotonicCalibrator(), config=GateConfig(target_fpr=deploy_fpr),
    )
    word_gate.fit(s_word, lab_word)
    thr["jepa_word_gate"] = word_gate
    # NOTE: a stray `del ctx_classes` lived here (leftover from the walrus
    # refactor) and would raise UnboundLocalError at calibrate/gate-eval/e2e
    # time -- ctx_classes is not a name in this scope. Removed 2026-12-23.
    return thr


# ---------------------------------------------------------------------------
# evaluation (zh metrics; same schema as rpe.evaluate_block)
# ---------------------------------------------------------------------------

def evaluate_block_zh(method: str, pos_refs: list[list[str]],
                      pos_spans: list[list[tuple[int, int]]],
                      pos_hyps: list[list[str]], pos_items: list[dict],
                      bias_pos: list[list[str]],
                      pos_injected: list[list[str]] | None,
                      anti_refs: list[list[str]], anti_hyps: list[list[str]],
                      anti_items: list[dict], bias_anti: list[list[str]],
                      anti_injected: list[list[str]] | None) -> dict:
    """Compute the zh metric block for one method on one config.

    Mirrors ``run_pivot_e2e.evaluate_block`` with CER replacing WER:
    hotword recall / count-aware F1 / occurrence KER (substring matching),
    B-CER / U-CER on CORRECTED references that contain the spoken hotword
    (span-based bias attribution), background CER, anti-context per-item
    false-accept (Zhao 2019, substring generalization), pooled overall CER,
    and gate internals when injection lists are provided.

    Args:
        method: Method label (for the output dict).
        pos_refs: Corrected reference token lists (positive set).
        pos_spans: Bias spans per corrected reference (positive set).
        pos_hyps: Hypothesis token lists (positive set).
        pos_items: Positive-set metas.
        bias_pos: Per-item bias lists (positive set).
        pos_injected: Per-item injected word lists (None for no_gate/always_boost).
        anti_refs: Reference tokens (anti set; base text, no insertion).
        anti_hyps: Hypothesis token lists (anti set).
        anti_items: Anti-set metas.
        bias_anti: Per-item bias lists (anti set).
        anti_injected: Per-item injected word lists (None for base arms).

    Returns:
        Metrics dict including per-item arrays (for downstream CIs).
    """
    recalls, f1s, kers, pos_cers, b_cers, u_cers = [], [], [], [], [], []
    precs = []
    pos_eds, pos_ref_lens = [], []
    for ref, spans, hyp, it, bl in zip(pos_refs, pos_spans, pos_hyps,
                                       pos_items, bias_pos):
        occ = ([(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
               if it.get("word") else [])
        rec, prec, f1 = zh_lang.zh_hotword_recall_f1(occ, ref, hyp, bl)
        recalls.append(rec)
        precs.append(prec)
        f1s.append(f1)
        kers.append(zh_lang.zh_occurrence_ker(occ, hyp))
        pos_cers.append(zh_lang.zh_cer(ref, hyp))
        b_cers.append(zh_lang.zh_b_cer(ref, hyp, spans))
        u_cers.append(zh_lang.zh_u_cer(ref, hyp, spans))
        pos_eds.append(edit_distance(ref, hyp))
        pos_ref_lens.append(len(ref))
    # anti side: per-item false-accept (a bias word's character sequence
    # appears in the hypothesis although the reference does not contain it)
    fa_hits, anti_cers, anti_eds, anti_ref_lens = 0, [], [], []
    for ref, hyp, bl in zip(anti_refs, anti_hyps, bias_anti):
        if any(zh_lang._count_subseq(hyp, list(w)) > 0
               and zh_lang._count_subseq(ref, list(w)) == 0 for w in bl):
            fa_hits += 1
        anti_cers.append(zh_lang.zh_cer(ref, hyp))
        anti_eds.append(edit_distance(ref, hyp))
        anti_ref_lens.append(len(ref))
    anti_fa = fa_hits / max(1, len(anti_items))
    # gate internals (identical semantics to EN; CJK .lower() is a no-op)
    gate = {}
    if pos_injected is not None:
        true_inj, cand_pos = [], []
        for it, inj, bl in zip(pos_items, pos_injected, bias_pos):
            true_word = (it.get("word") or "").lower()
            if not true_word:
                true_inj.append(1.0)
                cand_pos.append(0.0)
                continue
            inj_cf = {w.lower() for w in inj}
            true_inj.append(1.0 if true_word in inj_cf else 0.0)
            distr_cand = [w for w in bl if w.lower() != true_word]
            distr_inj = [w for w in inj if w.lower() != true_word]
            cand_pos.append(len(distr_inj) / max(1, len(distr_cand)))
        gate["gate_tpr_true"] = round(float(np.mean(true_inj)), 4)
        gate["gate_fpr_cand_pos"] = round(float(np.mean(cand_pos)), 4)
    if anti_injected is not None:
        per_cand, any_fa = [], []
        for inj, bl in zip(anti_injected, bias_anti):
            per_cand.append(len(inj) / max(1, len(bl)))
            any_fa.append(1.0 if inj else 0.0)
        gate["gate_fpr_cand_anti"] = round(float(np.mean(per_cand)), 4) if per_cand else 0.0
        gate["gate_any_fa_anti"] = round(float(np.mean(any_fa)), 4) if any_fa else 0.0
    total_ed = sum(pos_eds) + sum(anti_eds)
    total_ref = sum(pos_ref_lens) + sum(anti_ref_lens)

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "method": method,
        "hotword_recall": _mean(recalls),
        "hotword_f1": _mean(f1s),
        "occurrence_ker": _mean(kers),
        "pos_background_cer": _mean(pos_cers),
        "b_cer": _mean(b_cers),
        "u_cer": _mean(u_cers),
        "anti_false_accept": round(float(anti_fa), 4),
        "anti_background_cer": _mean(anti_cers),
        "overall_cer": round(total_ed / max(1, total_ref), 4),
        "n_pos": len(pos_items),
        "n_anti": len(anti_items),
        **gate,
        "per_item": {
            "recall": [round(r, 4) for r in recalls],
            "f1": [round(r, 4) for r in f1s],
            # additive (canonical-basis unification 2026-12-26): per-item
            # precision export -- same keys as the FireRed runners'
            # per_item, enabling runner-agnostic precision derivation.
            "precision": [round(r, 4) for r in precs],
            "b_cer": [round(r, 4) for r in b_cers],
            "u_cer": [round(r, 4) for r in u_cers],
            "pos_cer": [round(r, 4) for r in pos_cers],
            "ker": [round(r, 4) for r in kers],
            "anti_cer": [round(r, 4) for r in anti_cers],
            "pos_ed": pos_eds,
            "pos_ref_len": pos_ref_lens,
            "anti_ed": anti_eds,
            "anti_ref_len": anti_ref_lens,
        },
    }


# ---------------------------------------------------------------------------
# first-pass hypotheses + e2e config (zh decode)
# ---------------------------------------------------------------------------

def first_pass_hypotheses_zh(asr: WhisperASR, waves: list[np.ndarray],
                             cache_key: str, batch_size: int = 8) -> list[list[str]]:
    """Unbiased zh first-pass transcription with a disk cache (zh-local dir).

    Args:
        asr: WhisperASR instance.
        waves: Utterance waveforms.
        cache_key: Cache file stem under V2_ZH_DIR/cache.
        batch_size: Decoding batch size.

    Returns:
        List of hypothesis token lists (character-level).
    """
    path = _cache_path(f"hyps_zh_{cache_key}.json")
    if path.exists():
        return load_json(path)
    hyps, _ = asr.transcribe(waves, batch_size=batch_size, language="zh",
                             tokenize_fn=zh_lang.tokenize_zh)
    save_json(path, hyps)
    log(f"zh first-pass cached: {path.name} ({len(hyps)} utterances)")
    return hyps


def run_v2_e2e_config_zh(seed: int, n_bias: int, ctx: dict, thr: dict) -> dict:
    """Run every arm for one (seed, N) config and evaluate on corrected refs.

    Mirrors ``run_v2_core.run_v2_e2e_config`` (same arms / bias lists /
    injection logic / fusion path); zh deltas: native scoring caches, no
    pivot hypothesis reuse, ``language="zh"`` decoding with character-level
    tokenization and bare-only fusion encoding.

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        ctx: Shared context (waves / refs / asr / alpha_gate / tag...).
        thr: Deployment thresholds from :func:`compute_gate_thresholds_zh`.

    Returns:
        Dict arm -> metrics block (evaluate_block_zh schema + gate internals).
    """
    asr = ctx["asr"]
    tag = ctx["tag"]
    k_pos, k_anti = subset_for(n_bias, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
    pos_waves, pos_items = ctx["pos_waves"][:k_pos], ctx["pos_items"][:k_pos]
    anti_waves, anti_items = ctx["anti_waves"][:k_anti], ctx["anti_items"][:k_anti]
    pos_refs, pos_spans = ctx["pos_refs"][:k_pos], ctx["pos_spans"][:k_pos]
    anti_refs = ctx["anti_refs"][:k_anti]
    if (k_pos, k_anti) != (len(ctx["pos_items"]), len(ctx["anti_items"])):
        log(f"zh N={n_bias}: subset {k_pos} pos / {k_anti} anti")

    bias_pos, bias_anti, _nm = bias_lists_for_zh(seed, n_bias, ctx)
    bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
    disc_pos, car_pos = get_e2e_scores_zh(seed, n_bias, "pos", ctx)
    disc_anti, car_anti = get_e2e_scores_zh(seed, n_bias, "anti", ctx)

    hyps_pos0 = first_pass_hypotheses_zh(asr, pos_waves, f"b0_pos_n{k_pos}__{tag}")
    hyps_anti0 = first_pass_hypotheses_zh(asr, anti_waves, f"b0_anti_n{k_anti}__{tag}")

    def _hyps(arm: str, waves: list, lists: list, set_name: str,
              hyps_first: list) -> list:
        path = _cache_path(
            f"hyps_zh_{arm}_s{seed}_n{n_bias}__{tag}_{set_name}_a{ctx['alpha_gate']}.json")
        if path.exists() and not ctx.get("no_cache"):
            return load_json(path)
        if not any(lists):
            # empty injection == no biasing: identical to the first-pass decode
            save_json(path, hyps_first)
            return hyps_first
        h, _t = asr.transcribe(waves, lists, alpha_gate=ctx["alpha_gate"],
                               batch_size=8, language="zh",
                               tokenize_fn=zh_lang.tokenize_zh, bare_only=True)
        save_json(path, h)
        return h

    blocks: dict = {}
    for arm in ARMS:
        if arm == "no_gate":
            inj_pos, inj_anti = None, None
            hyps_pos, hyps_anti = hyps_pos0, hyps_anti0
        elif arm == "always_boost":
            inj_pos = [list(bl) for bl in bias_pos]
            inj_anti = [list(bl) for bl in bias_anti]
            hyps_pos = _hyps(arm, pos_waves, inj_pos, "pos", hyps_pos0)
            hyps_anti = _hyps(arm, anti_waves, inj_anti, "anti", hyps_anti0)
        else:
            inj_pos = injection_lists(arm, disc_pos, car_pos, bias_pos, thr, n_bias)
            inj_anti = injection_lists(arm, disc_anti, car_anti, bias_anti,
                                       thr, n_bias)
            hyps_pos = _hyps(arm, pos_waves, inj_pos, "pos", hyps_pos0)
            hyps_anti = _hyps(arm, anti_waves, inj_anti, "anti", hyps_anti0)
        gate_pos = inj_pos if arm in GATED_ARMS else None
        gate_anti = inj_anti if arm in GATED_ARMS else None
        blocks[arm] = evaluate_block_zh(
            arm, pos_refs, pos_spans, hyps_pos, pos_items, bias_pos, gate_pos,
            anti_refs, hyps_anti, anti_items, bias_anti, gate_anti,
        )
    log(
        f"zh N={n_bias} seed={seed}: recall "
        + " ".join(f"{a}={blocks[a]['hotword_recall']}" for a in ARMS)
        + " | anti_fa " + " ".join(f"{a}={blocks[a]['anti_false_accept']}"
                                   for a in ARMS)
    )
    return blocks


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

def stage_verify(args: argparse.Namespace) -> int:
    """Run the zh Phase-0 asset verification and write the report.

    Checks: word-list isolation (blocks disjoint, distractors/core disjoint,
    calibration lists exclude e2e hotwords), nm coverage, corrected-reference
    span validity (b_tokens > 0 analog), anti-side base-text refs, checkpoint
    load + disc-score range, CAR template coverage, TTS cache completeness,
    scoring determinism, and the inherited alpha_gate constant.

    Args:
        args: Parsed CLI args.

    Returns:
        Exit code (0 ok, 1 when a check fails).
    """
    ctx = build_ctx_zh(args)
    tag = ctx["tag"]
    vocab = ctx["vocab"]
    report: dict = {"meta": {"gpu": ctx["gpu_name"], "lang": "zh",
                             "checkpoint": ctx["ckpt_dir"],
                             "alpha_gate": ALPHA_GATE_DEFAULT,
                             "alpha_gate_note": "inherited EN s3 grid pick "
                                                "(same-fusion-settings clause)"},
                    "checks": {}}
    checks = report["checks"]

    # word-list isolation
    blocks = {k: set(v) for k, v in vocab["blocks"].items()}
    disj = (not (blocks["train"] & blocks["val"])
            and not (blocks["val"] & blocks["test"])
            and not (blocks["train"] & blocks["test"]))
    dist_disj = not (set(vocab["distractors"]) & set(vocab["core"]))
    e2e_hotwords = {str(it.get("word")) for it in ctx["pos_items"] if it.get("word")}
    cal_lists = build_cal_candidate_lists_zh(vocab, ctx["cal_items"][:50], 100,
                                             exclude_words=e2e_hotwords)
    isolation_ok = disj and dist_disj and all(
        not (set(cl) & e2e_hotwords) for cl in cal_lists)
    checks["word_list_isolation"] = {
        "blocks_disjoint": bool(disj), "distractors_disjoint_core": bool(dist_disj),
        "cal_lists_exclude_e2e_hotwords": isolation_ok,
        "nm_coverage": vocab.get("nm_stats", {}).get("nm_coverage"),
    }

    # corrected-reference span validity (b_tokens > 0 analog)
    span_ok = True
    in_range = 0
    for it, ref, spans, w in zip(ctx["pos_items"], ctx["pos_refs"],
                                 ctx["pos_spans"], ctx["pos_waves"]):
        if not spans:
            span_ok = False
            continue
        for s, e in spans:
            if not (0 <= s < e <= len(ref)):
                span_ok = False
            if ref[s:e] != list(it["word"]):
                span_ok = False
        if it.get("pos_span_s"):
            dur = float(len(w)) / 16000.0
            if it["pos_span_s"][0] / dur <= 1.0:
                in_range += 1
    checks["spoken_reference_spans"] = {
        "all_spans_valid": bool(span_ok),
        "n_pos": len(ctx["pos_items"]),
        "span_start_within_audio_frac": round(in_range / max(1, len(ctx["pos_items"])), 4),
    }

    # anti side: base-text refs, no hotword items
    checks["anti_side"] = {
        "n_items": len(ctx["anti_items"]),
        "any_item_has_hotword": any(it.get("word") for it in ctx["anti_items"]),
        "refs_are_base_text": all(
            ar == zh_lang.tokenize_zh(it["text"])
            for ar, it in zip(ctx["anti_refs"], ctx["anti_items"])),
    }

    # checkpoint + disc-score range + determinism (5 items, N=20 lists)
    bias_pos, _bias_anti, nm_map = bias_lists_for_zh(SEEDS_DEFAULT[0], 20, ctx)
    s1, _ = rpe.score_words_sliding(
        ctx["model"], ctx["pos_waves"][:5], bias_pos[:5], nm_map,
        ctx["frontend"], ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
        seed_base=SEEDS_DEFAULT[0] + 31, ms_per_phoneme=ZH_MS_PER_SYLLABLE,
    )
    s2, _ = rpe.score_words_sliding(
        ctx["model"], ctx["pos_waves"][:5], bias_pos[:5], nm_map,
        ctx["frontend"], ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
        seed_base=SEEDS_DEFAULT[0] + 31, ms_per_phoneme=ZH_MS_PER_SYLLABLE,
    )
    range_ok = all(0.0 <= float(v[0]) <= 1.0 for v in s1 if len(v))
    det_ok = all(np.array_equal(np.asarray(a), np.asarray(b))
                 for a, b in zip(s1, s2) if len(a) and len(b))
    checks["modea_checkpoint"] = {
        "disc_range_ok": bool(range_ok), "deterministic_rescore": bool(det_ok),
        "n_compared": sum(1 for v in s1 if len(v)),
    }

    # CAR template coverage + TTS cache completeness (sampled)
    pool = sorted(set(vocab["core"]) | set(vocab["distractors"]))
    checks["car_templates"] = {
        "n_words": len(pool),
        "coverage": round(sum(1 for w in pool if w in ctx["templates"]) / len(pool), 4),
    }
    from tts_backend import make_backend
    from build_experiment_data_zh import ALL_VOICES_ZH
    sample_words = sorted(
        set(vocab["blocks"]["train"]) | set(vocab["blocks"]["val"])
        | set(vocab["blocks"]["test"]))[:200]
    nm_needed = {vocab["nm_map"][w] for w in sample_words
                 if w in vocab["nm_map"]}
    tts_missing = 0
    for voice in ALL_VOICES_ZH:
        backend = make_backend(voice, TTS_CACHE_ZH, PIPER_MODELS)
        tts_missing += sum(1 for w in sample_words if not backend.has(w))
    checks["tts_cache"] = {"sampled_words": len(sample_words) * len(ALL_VOICES_ZH),
                           "n_missing_in_sample": tts_missing,
                           "note": "holdout voice covers insert-critical only "
                                   "(template words excluded by design)"}

    ok = (isolation_ok and span_ok
          and checks["anti_side"]["refs_are_base_text"]
          and not checks["anti_side"]["any_item_has_hotword"]
          and range_ok and det_ok
          and checks["car_templates"]["coverage"] == 1.0
          and tts_missing == 0)
    report["pass"] = bool(ok)
    save_json(V2_ZH_DIR / f"phase0_verification__{tag}.json", report)
    log(f"zh phase0 verification: pass={ok} -> phase0_verification__{tag}.json")
    # NOTE: no `del torch` -- torch is a module-level import here; a `del`
    # inside this function makes the name local -> UnboundLocalError AFTER
    # the report is written (same bug class as train_verifier_zh.py).
    return 0 if ok else 1


def stage_smoke(args: argparse.Namespace) -> int:
    """Run the zh skeleton smoke test (injection effective, recall not hurt).

    Args:
        args: Parsed CLI args (limit_pos optional).

    Returns:
        Exit code (0 ok, 1 when the skeleton fails the smoke criteria).
    """
    args.limit_pos = args.limit_pos or 12
    ctx = build_ctx_zh(args, need_model=False)
    seed = SEEDS_DEFAULT[0]
    n = 5
    bias_pos, _bias_anti, _nm = bias_lists_for_zh(seed, n, ctx)
    asr = ctx["asr"]
    hyps0, _ = asr.transcribe(ctx["pos_waves"][:args.limit_pos], batch_size=8,
                              language="zh", tokenize_fn=zh_lang.tokenize_zh)
    inj_boost = [list(bl) for bl in bias_pos]
    hyps1, _ = asr.transcribe(ctx["pos_waves"][:args.limit_pos], inj_boost,
                              alpha_gate=ALPHA_GATE_DEFAULT, batch_size=8,
                              language="zh", tokenize_fn=zh_lang.tokenize_zh,
                              bare_only=True)

    def _recalls(hyps: list) -> float:
        rs = []
        for it, ref, hyp in zip(ctx["pos_items"][:args.limit_pos],
                                ctx["pos_refs"][:args.limit_pos], hyps):
            occ = ([(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
                   if it.get("word") else [])
            r, _p, _f = zh_lang.zh_hotword_recall_f1(
                occ, ref, hyp, [it["word"]] if it.get("word") else [])
            rs.append(r)
        return float(np.mean(rs))

    r0, r1 = _recalls(hyps0), _recalls(hyps1)
    ok = bool(any(inj_boost) and r1 >= r0)
    report = {
        "lang": "zh", "n_items": args.limit_pos, "n_bias": n,
        "injection_nonempty": bool(any(inj_boost)),
        "recall_no_bias": round(r0, 4), "recall_always_boost": round(r1, 4),
        "pass": ok,
    }
    save_json(V2_ZH_DIR / f"smoke__{ctx['tag']}.json", report)
    log(f"zh smoke: {report}")
    return 0 if ok else 1


def stage_calscore(args: argparse.Namespace) -> int:
    """Score the zh calibration splits (single-candidate + per-N + hybrid)."""
    ctx = build_ctx_zh(args, need_asr=False)
    cal_single_zh(ctx)
    for n in args.ns:
        score_calibration_zh(ctx, n)
    # The 21-candidate hybrid blob feeds the word-level gates at every N.
    hybrid_zh(ctx)
    return 0


def stage_score(args: argparse.Namespace) -> int:
    """Compute (or reuse) zh e2e gate scores for the given seeds and sweep."""
    ctx = build_ctx_zh(args, need_asr=False)
    for seed in args.seeds:
        for n in args.n_sweep:
            get_e2e_scores_zh(seed, n, "pos", ctx)
            get_e2e_scores_zh(seed, n, "anti", ctx)
    return 0


def stage_b0(args: argparse.Namespace) -> int:
    """Precompute the seed-independent zh first-pass hypotheses once."""
    ctx = build_ctx_zh(args, need_model=False)
    for n in args.n_sweep:
        k_pos, k_anti = subset_for(n, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
        first_pass_hypotheses_zh(ctx["asr"], ctx["pos_waves"][:k_pos],
                                 f"b0_pos_n{k_pos}__{ctx['tag']}")
        first_pass_hypotheses_zh(ctx["asr"], ctx["anti_waves"][:k_anti],
                                 f"b0_anti_n{k_anti}__{ctx['tag']}")
    return 0


def _utt_ns_for(args: argparse.Namespace) -> tuple:
    """Return the utt-level calibration counts implied by the CLI sweep."""
    return tuple(sorted({n if n in UTT_CAL_NS else 100 for n in args.n_sweep} | {0}))


def stage_calibrate(args: argparse.Namespace) -> int:
    """Fit all zh gate calibrations and write the calibration report."""
    ctx = build_ctx_zh(args, need_model=False, need_asr=False)
    gates = fit_all_gates_zh(ctx, args.target_fprs, ns=_utt_ns_for(args))
    summary = {k: v for k, v in gates.items() if k != "_fit"}
    save_json(V2_ZH_DIR / f"calibration_zh__{ctx['tag']}.json", summary)
    log(f"calibration_zh written: gates={sorted(summary)}")
    return 0


def stage_gate_eval(args: argparse.Namespace) -> int:
    """Compute the zh gate-level precision/false-accept metrics per gate x N."""
    ctx = build_ctx_zh(args, need_model=False, need_asr=False)
    ns = _utt_ns_for(args)
    gates = fit_all_gates_zh(ctx, args.target_fprs, ns=ns)
    out: dict = {"meta": {"deploy_fpr": DEPLOY_FPR,
                          "target_fprs": list(args.target_fprs), "lang": "zh"},
                 "gates": {}}
    hyb = hybrid_zh(ctx)
    classes = hyb["classes"]
    for name, which in (("jepa_word", "disc"), ("car_word", "car")):
        s = np.asarray([v for row in hyb[which] for v in row])
        lab = np.asarray([
            (1 if classes[i] == "present" else 0) if j == 0 else 0
            for i in range(len(hyb[which])) for j in range(len(hyb[which][i]))
        ])
        out["gates"][name] = _gate_summary(s, lab, gates[name],
                                           args.target_fprs,
                                           gates[name].get("reliability"))
    for n_cand in ns:
        key = f"utt_n{n_cand}"
        for gate_name in ("jepa", "car"):
            fit = gates["_fit"][key][gate_name]
            rows = gates["_fit"][key]["_rows_car" if gate_name == "car"
                                    else "_rows_disc"]
            lab = gates["_fit"][key]["_labels"]
            stat = _utt_rows(rows)
            fin = np.isfinite(stat)
            summary = _gate_summary(
                stat[fin], lab[fin], fit, args.target_fprs,
                gates[key].get("jepa_reliability") if gate_name == "jepa" else None)
            # Deployed-rule transparency: operating_points above describe the
            # STRICT target-FPR rule on the calibration split; record the
            # threshold actually deployed at DEPLOY_FPR -- identical under the
            # strict rule, rank fallback (+ honest overshoot) when the ceiling
            # tie mass makes the strict rule infeasible (the WS3 ZH bug).
            _dep_t, dep_meta = _utt_deploy_threshold(stat[fin], lab[fin],
                                                     DEPLOY_FPR)
            summary["deploy_threshold"] = dep_meta
            out["gates"][f"{gate_name}_utt_n{n_cand}"] = summary
    save_json(V2_ZH_DIR / f"gate_metrics__{ctx['tag']}.json", out)
    _write_gate_csv(out, V2_ZH_DIR / f"gate_metrics__{ctx['tag']}.csv")
    log(f"zh gate metrics written -> gate_metrics__{ctx['tag']}.json/csv")
    return 0


def stage_e2e(args: argparse.Namespace) -> int:
    """Run the zh decode+evaluation sweep for ONE seed (all N, all arms)."""
    if len(args.seeds) != 1:
        raise ValueError("stage e2e runs one seed per process; got "
                         f"{args.seeds}")
    seed = args.seeds[0]
    ctx = build_ctx_zh(args)
    ctx["alpha_gate"] = args.alpha_gate or ALPHA_GATE_DEFAULT
    thr = compute_gate_thresholds_zh(ctx, ns=_utt_ns_for(args))
    out_path = V2_ZH_DIR / f"v2zh_results_s{seed}__{ctx['tag']}.json"
    results: dict = {"meta": {"seed": seed, "n_sweep": args.n_sweep,
                              "arms": list(ARMS), "deploy_fpr": DEPLOY_FPR,
                              "alpha_gate": ctx["alpha_gate"], "lang": "zh",
                              "model": "whisper-large-v3 (frozen)",
                              "checkpoint": ctx["ckpt_dir"],
                              "gpu": ctx["gpu_name"],
                              "subsets": {str(k): v for k, v in SUBSETS.items()}},
                     "seed_results": {}}
    if out_path.exists() and not args.no_cache:
        results = load_json(out_path)
    prev_ns = [int(x) for x in results["meta"].get("n_sweep", [])]
    results["meta"]["n_sweep"] = sorted(set(prev_ns) | set(args.n_sweep))
    for n in args.n_sweep:
        results["seed_results"][str(n)] = run_v2_e2e_config_zh(seed, n, ctx, thr)
        save_json(out_path, results)
        log(f"saved zh seed={seed} N={n} -> {out_path.name}")
    return 0


def _merge_results_zh(args: argparse.Namespace) -> dict:
    """Merge the per-seed zh results files into one nested results dict."""
    tag = args.tag
    merged: dict = {"meta": None, "seeds": {}}
    for seed in args.seeds:
        path = V2_ZH_DIR / f"v2zh_results_s{seed}__{tag}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing per-seed results: {path}")
        blob = load_json(path)
        if merged["meta"] is None:
            merged["meta"] = blob["meta"]
        merged["seeds"][str(seed)] = blob["seed_results"]
    merged["meta"]["seeds"] = [int(s) for s in args.seeds]
    return merged


def _write_tidy_zh(results: dict, path: Path) -> None:
    """Flatten the nested zh results dict into a tidy (seed, n, arm, metric) CSV."""
    skip = {"method", "per_item", "n_pos", "n_anti"}
    rows = []
    for seed_s, n_block in results.get("seeds", {}).items():
        for n_s, arms in n_block.items():
            for arm, block in arms.items():
                for k, v in block.items():
                    if k in skip or isinstance(v, (dict, list)):
                        continue
                    rows.append({"seed": seed_s, "n_bias": n_s, "arm": arm,
                                 "metric": k, "value": v})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "n_bias", "arm", "metric", "value"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def stage_analyze(args: argparse.Namespace) -> int:
    """Merge per-seed zh results into summary tables, bootstrap CIs, verdict."""
    tag = args.tag
    results = _merge_results_zh(args)
    gm_path = V2_ZH_DIR / f"gate_metrics__{tag}.json"
    gate_metrics = load_json(gm_path) if gm_path.exists() else None
    seeds = args.seeds
    n_sweep = sorted(set(args.n_sweep)
                     | {int(x) for x in results["meta"].get("n_sweep", [])})

    # ---- cross-seed mean+-std per (N, arm) --------------------------------
    summary: dict = {}
    for n in n_sweep:
        summary[str(n)] = {}
        for arm in ARMS:
            per_seed = [
                results["seeds"][str(s)][str(n)][arm]
                for s in seeds if str(n) in results["seeds"].get(str(s), {})
            ]
            if not per_seed:
                continue
            agg = {"n_seeds": len(per_seed)}
            for k in KEY_METRICS_ZH:
                vals = [b[k] for b in per_seed
                        if k in b and not isinstance(b[k], (dict, list))
                        and b[k] is not None]
                if vals:
                    agg[k] = {"mean": round(float(np.mean(vals)), 4),
                              "std": round(float(np.std(vals)), 4)}
            summary[str(n)][arm] = agg
    results["summary"] = summary

    # ---- paired bootstrap CIs (seed-averaged per-item series) --------------
    boot: dict = {}
    for n in n_sweep:
        boot[str(n)] = {}
        per_arm_items: dict = {}
        blocks_by_arm = {}
        for arm in ARMS:
            blocks = [results["seeds"][str(s)][str(n)][arm]
                      for s in seeds if str(n) in results["seeds"].get(str(s), {})]
            if blocks:
                blocks_by_arm[arm] = blocks
        for arm, blocks in blocks_by_arm.items():
            pi = blocks[0].get("per_item")
            if not pi:
                continue
            n_items = len(pi["recall"])
            per_arm_items[arm] = {}
            for metric in ("recall", "b_cer", "u_cer"):
                per_arm_items[arm][metric] = [
                    round(float(np.mean([b["per_item"][metric][i] for b in blocks])), 4)
                    for i in range(n_items)
                ]
            per_arm_items[arm]["_ed_pos"] = [
                float(np.mean([b["per_item"]["pos_ed"][i] for b in blocks]))
                for i in range(n_items)]
            per_arm_items[arm]["_ref_pos"] = [
                float(np.mean([b["per_item"]["pos_ref_len"][i] for b in blocks]))
                for i in range(n_items)]
            n_anti = len(blocks[0]["per_item"]["anti_ed"])
            per_arm_items[arm]["_ed_anti"] = [
                float(np.mean([b["per_item"]["anti_ed"][i] for b in blocks]))
                for i in range(n_anti)]
            per_arm_items[arm]["_ref_anti"] = [
                float(np.mean([b["per_item"]["anti_ref_len"][i] for b in blocks]))
                for i in range(n_anti)]
        for a_arm, b_arm in CONTRASTS:
            if a_arm not in per_arm_items or b_arm not in per_arm_items:
                continue
            key = f"{a_arm}__minus__{b_arm}"
            boot[str(n)][key] = {}
            for metric in ("recall", "b_cer", "u_cer"):
                if metric in per_arm_items[a_arm] and metric in per_arm_items[b_arm]:
                    boot[str(n)][key][metric] = paired_bootstrap_ci(
                        per_arm_items[a_arm][metric], per_arm_items[b_arm][metric],
                        seed=n)
            boot[str(n)][key]["overall_cer"] = _pooled_wer_boot_split(
                per_arm_items[a_arm]["_ed_pos"], per_arm_items[a_arm]["_ref_pos"],
                per_arm_items[a_arm]["_ed_anti"], per_arm_items[a_arm]["_ref_anti"],
                per_arm_items[b_arm]["_ed_pos"], per_arm_items[b_arm]["_ref_pos"],
                per_arm_items[b_arm]["_ed_anti"], per_arm_items[b_arm]["_ref_anti"],
                seed=n)
    results["bootstrap"] = boot

    # ---- CAR top-K retrieval diagnostic ------------------------------------
    vocab = common.read_json(VOCAB_ZH_NM)
    pos_items_full = scoring.load_set("e2e_pos", root=INSERTED_ZH)[1]
    retrieval: dict = {}
    for n in n_sweep:
        k_pos, _ = subset_for(n, len(pos_items_full), 300)
        retrieval[str(n)] = {}
        for s in seeds:
            path = _cache_path(f"e2e_scores_zh_s{s}_n{n}__{tag}_pos.json")
            if not path.exists():
                continue
            blob = load_json(path)
            bl = build_bias_lists_zh(pos_items_full[:k_pos], vocab, n, seed=int(s))
            retrieval[str(n)][str(s)] = retrieval_recall_at_k(
                [np.asarray(r) for r in blob["car"]], bl,
                [it.get("word") for it in pos_items_full[:k_pos]])

    save_json(V2_ZH_DIR / f"bootstrap_ci__{tag}.json", boot)
    save_json(V2_ZH_DIR / f"retrieval_diag__{tag}.json", retrieval)
    save_json(V2_ZH_DIR / f"v2zh_results__{tag}.json", results)
    _write_tidy_zh(results, V2_ZH_DIR / f"v2zh_results__{tag}_tidy.csv")

    md = _summary_markdown_zh(results, summary, gate_metrics, boot, retrieval)
    (V2_ZH_DIR / f"v2zh_summary__{tag}.md").write_text(md, encoding="utf-8")
    log(f"zh analysis written -> v2zh_summary__{tag}.md")
    print(md)
    return 0


def _summary_markdown_zh(results: dict, summary: dict, gate_metrics: dict | None,
                         boot: dict, retrieval: dict) -> str:
    """Render the zh markdown summary (headline tables + bootstrap)."""
    lines = ["# V2.0 core experiment summary -- Simplified Chinese (AISHELL-1)", ""]
    meta = results["meta"]
    seeds = results.get("seeds")
    seeds_str = (", ".join(sorted(seeds)) if isinstance(seeds, dict) and seeds
                 else meta.get("seed"))
    lines.append(f"- seeds: {seeds_str}, N sweep: {meta['n_sweep']}")
    lines.append(f"- deploy target FPR: {meta['deploy_fpr']}, "
                 f"alpha_gate: {meta['alpha_gate']} (inherited EN protocol)")
    lines.append(f"- metrics: CER (zh); windows: {ZH_MS_PER_SYLLABLE} ms/syllable, "
                 f"CAR {ZH_FRAMES_PER_SYLLABLE} frames/syllable")
    lines.append("")
    lines.append("| N | arm | " + " | ".join(KEY_METRICS_ZH) + " |")
    lines.append("|---|---|" + "---|" * len(KEY_METRICS_ZH))
    for n_s in sorted(summary, key=int):
        for arm in ARMS:
            agg = summary[n_s].get(arm)
            if not agg:
                continue
            cells = []
            for m in KEY_METRICS_ZH:
                v = agg.get(m)
                cells.append(f"{v['mean']:.3f}±{v['std']:.3f}" if v else "—")
            lines.append(f"| {n_s} | {arm} | " + " | ".join(cells) + " |")
    lines.append("")
    if gate_metrics:
        lines += [
            "## Gate-level discrimination + calibration (zh calibration splits)", "",
            "| gate | AUC | FPR@95%TPR | ECE(iso,CV5) | ECE(platt,CV5) | "
            "recall@FPR1% | recall@FPR5% |",
            "|---|---|---|---|---|---|---|"]
        for gate, d in gate_metrics["gates"].items():
            op = d.get("operating_points", {})
            r1 = op.get("0.01", {}).get("tpr")
            r5 = op.get("0.05", {}).get("tpr")
            lines.append(f"| {gate} | {d.get('auc')} | {d.get('fpr_at_95tpr')} | "
                         f"{d.get('ece_iso_cv5')} | {d.get('ece_platt_cv5')} | "
                         f"{r1} | {r5} |")
        lines.append("")
    lines += ["## Paired bootstrap (95% CI of mean per-item difference, "
              "seed-averaged)", ""]
    for n_s in sorted(boot, key=int):
        for key, mets in boot[n_s].items():
            for metric, ci in mets.items():
                if isinstance(ci, dict) and ci.get("ci95", [None])[0] is not None:
                    lines.append(f"- N={n_s} {key} / {metric}: "
                                 f"Δ={ci['diff_mean']:+.4f} "
                                 f"CI [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}]")
    if retrieval:
        lines += ["", "## CAR top-K retrieval recall (zh, mean over seeds)", ""]
        for n_s in sorted(retrieval, key=int):
            per_seed = retrieval[n_s]
            if not per_seed:
                continue
            means = {k: round(float(np.mean(
                [d[str(k)] for d in per_seed.values() if d.get(str(k)) is not None])), 4)
                for k in K_GRID}
            lines.append(f"- N={n_s}: " + ", ".join(f"R@{k}={v}" for k, v in means.items()))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# bilingual comparison (EN v2_core x zh v2_ws3_bilingual)
# ---------------------------------------------------------------------------

def stage_compare(args: argparse.Namespace) -> int:
    """Build the EN-vs-zh bilingual comparison table from both result trees.

    Reads the EN v2 core summary (``outputs/experiments/v2_core/``) and the
    zh summary (this workstream), aligns on common (N, arm), and writes
    ``bilingual_comparison.{csv,json,md}`` plus a cross-language verdict on
    whether the calibrated-gate precision/false-accept gain holds in both.

    Args:
        args: Parsed CLI args (tag, seeds, n_sweep).

    Returns:
        Exit code (0 ok, 1 when an EN artifact is missing).
    """
    tag = args.tag
    en_results_path = EN_V2_DIR / "v2_results__v2.json"
    en_gates_path = EN_V2_DIR / "gate_metrics__v2.json"
    if not en_results_path.exists():
        log(f"EN results missing: {en_results_path} (run the EN v2 chain first)")
        return 1
    en_results = load_json(en_results_path)
    en_gates = load_json(en_gates_path) if en_gates_path.exists() else None
    zh_results = load_json(V2_ZH_DIR / f"v2zh_results__{tag}.json")
    zh_gates_path = V2_ZH_DIR / f"gate_metrics__{tag}.json"
    zh_gates = load_json(zh_gates_path) if zh_gates_path.exists() else None

    en_summary = en_results.get("summary", {})
    zh_summary = zh_results.get("summary", {})
    common_ns = sorted(set(en_summary) & set(zh_summary), key=int)

    # metric alignment: EN WER keys <-> zh CER keys (same definitions)
    metric_map = (
        ("hotword_recall", "hotword_recall"),
        ("hotword_f1", "hotword_f1"),
        ("occurrence_ker", "occurrence_ker"),
        ("b_wer", "b_cer"),
        ("u_wer", "u_cer"),
        ("pos_background_wer", "pos_background_cer"),
        ("anti_false_accept", "anti_false_accept"),
        ("anti_background_wer", "anti_background_cer"),
        ("overall_wer", "overall_cer"),
        ("gate_tpr_true", "gate_tpr_true"),
        ("gate_fpr_cand_pos", "gate_fpr_cand_pos"),
        ("gate_fpr_cand_anti", "gate_fpr_cand_anti"),
        ("gate_any_fa_anti", "gate_any_fa_anti"),
    )
    rows: list[dict] = []
    for n_s in common_ns:
        for arm in ARMS:
            en_agg = en_summary.get(n_s, {}).get(arm, {})
            zh_agg = zh_summary.get(n_s, {}).get(arm, {})
            if not en_agg or not zh_agg:
                continue
            for en_m, zh_m in metric_map:
                ev = en_agg.get(en_m)
                zv = zh_agg.get(zh_m)
                if ev is None or zv is None:
                    continue
                rows.append({"n_bias": n_s, "arm": arm, "metric": zh_m,
                             "en_mean": ev.get("mean"), "en_std": ev.get("std"),
                             "zh_mean": zv.get("mean"), "zh_std": zv.get("std")})

    # gate-level alignment (jepa vs car per level, per N)
    gate_rows: list[dict] = []
    if en_gates and zh_gates:
        for gk in en_gates.get("gates", {}):
            zk = gk
            if gk not in zh_gates.get("gates", {}):
                continue
            eg, zg = en_gates["gates"][gk], zh_gates["gates"][gk]
            for m in ("auc", "fpr_at_95tpr", "ece_iso_cv5", "ece_platt_cv5"):
                if eg.get(m) is None or zg.get(m) is None:
                    continue
                gate_rows.append({"gate": gk, "metric": m,
                                  "en": eg.get(m), "zh": zg.get(m)})

    # cross-language verdict: does the calibrated gate beat the heuristic
    # gate on precision/false-accept in BOTH languages?
    verdict: dict = {}
    for n_s in common_ns:
        v = {}
        for arm_pair in (("jepa_utt_gate", "car_utt_gate"),
                         ("jepa_word_gate", "car_word_gate")):
            ja, ha = arm_pair
            en_j = en_summary.get(n_s, {}).get(ja, {})
            en_h = en_summary.get(n_s, {}).get(ha, {})
            zh_j = zh_summary.get(n_s, {}).get(ja, {})
            zh_h = zh_summary.get(n_s, {}).get(ha, {})
            if not (en_j and en_h and zh_j and zh_h):
                continue
            v[f"{ja}__minus__{ha}"] = {
                "anti_fa_en": round(en_j.get("anti_false_accept", {}).get("mean", 1.0)
                                    - en_h.get("anti_false_accept", {}).get("mean", 1.0), 4),
                "anti_fa_zh": round(zh_j.get("anti_false_accept", {}).get("mean", 1.0)
                                    - zh_h.get("anti_false_accept", {}).get("mean", 1.0), 4),
                "recall_en": round(en_j.get("hotword_recall", {}).get("mean", 0.0)
                                   - en_h.get("hotword_recall", {}).get("mean", 0.0), 4),
                "recall_zh": round(zh_j.get("hotword_recall", {}).get("mean", 0.0)
                                   - zh_h.get("hotword_recall", {}).get("mean", 0.0), 4),
            }
        verdict[n_s] = v

    out = {"meta": {"en": str(en_results_path), "zh": str(V2_ZH_DIR),
                    "common_n": common_ns, "lang_units":
                        "en=WER, zh=CER (same metric definitions)"},
           "rows": rows, "gate_rows": gate_rows, "verdict": verdict}
    save_json(V2_ZH_DIR / "bilingual_comparison.json", out)
    with open(V2_ZH_DIR / "bilingual_comparison.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows
                           else ["n_bias", "arm", "metric", "en_mean", "en_std",
                                 "zh_mean", "zh_std"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = ["# Bilingual comparison: EN (LibriSpeech rare5k, WER) vs "
             "zh (AISHELL-1, CER)", ""]
    lines.append(f"- common N: {common_ns}; units: EN=WER, zh=CER "
                 "(definitions aligned per metric_map)")
    lines.append("")
    lines.append("| N | arm | recall EN/zh | anti-FA EN/zh | b EN/zh | u EN/zh | "
                 "overall EN/zh |")
    lines.append("|---|---|---|---|---|---|---|")
    for n_s in common_ns:
        for arm in ARMS:
            en_agg = en_summary.get(n_s, {}).get(arm, {})
            zh_agg = zh_summary.get(n_s, {}).get(arm, {})
            if not en_agg or not zh_agg:
                continue

            def _pair(en_m: str, zh_m: str) -> str:
                ev = en_agg.get(en_m, {}).get("mean")
                zv = zh_agg.get(zh_m, {}).get("mean")
                if ev is None or zv is None:
                    return "—"
                return f"{ev:.3f}/{zv:.3f}"

            lines.append(
                f"| {n_s} | {arm} | {_pair('hotword_recall', 'hotword_recall')} | "
                f"{_pair('anti_false_accept', 'anti_false_accept')} | "
                f"{_pair('b_wer', 'b_cer')} | {_pair('u_wer', 'u_cer')} | "
                f"{_pair('overall_wer', 'overall_cer')} |")
    lines.append("")
    lines.append("## Cross-language verdict (calibrated minus heuristic gate)")
    for n_s, v in verdict.items():
        for key, d in v.items():
            holds_fa = (d["anti_fa_en"] <= 0) == (d["anti_fa_zh"] <= 0) \
                if (d["anti_fa_en"] != 0 or d["anti_fa_zh"] != 0) else True
            lines.append(f"- N={n_s} {key}: Δanti-FA EN {d['anti_fa_en']:+.4f} / "
                         f"zh {d['anti_fa_zh']:+.4f}; Δrecall EN {d['recall_en']:+.4f} "
                         f"/ zh {d['recall_zh']:+.4f}"
                         + (" (direction consistent)" if holds_fa else
                            " (DIRECTION DIVERGES)"))
    if gate_rows:
        lines += ["", "## Gate-level (EN vs zh)", "",
                  "| gate | metric | EN | zh |", "|---|---|---|---|"]
        for r in gate_rows:
            lines.append(f"| {r['gate']} | {r['metric']} | {r['en']} | {r['zh']} |")
    md = "\n".join(lines)
    (V2_ZH_DIR / "bilingual_comparison.md").write_text(md, encoding="utf-8")
    log(f"bilingual comparison written -> {V2_ZH_DIR}/bilingual_comparison.*")
    print(md)
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    """Parse args and dispatch the requested zh stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["verify", "calscore", "score", "b0", "calibrate",
                                 "smoke", "e2e", "gate-eval", "analyze",
                                 "compare", "all"])
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_DEFAULT))
    parser.add_argument("--n-sweep", default="0,100",
                        help="zh primary sweep mirrors EN wave-1 (N in {0,100})")
    parser.add_argument("--ns", default="100",
                        help="calibration candidate counts for --stage calscore")
    parser.add_argument("--target-fprs", default="0.01,0.05")
    parser.add_argument("--alpha-gate", type=float, default=None,
                        help="fixed fusion bias (default: inherited EN pick 4.0)")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--limit-pos", type=int, default=None)
    parser.add_argument("--limit-anti", type=int, default=None)
    parser.add_argument("--tag", default="v2zh")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    args.seeds = [int(s) for s in args.seeds.split(",") if s]
    args.n_sweep = [int(s) for s in args.n_sweep.split(",") if s]
    args.ns = [int(s) for s in args.ns.split(",") if s]
    args.target_fprs = tuple(float(s) for s in args.target_fprs.split(",") if s)
    if args.quick:
        args.n_sweep = [5]
        args.ns = [20]
        args.limit_pos = args.limit_pos or 20
        args.limit_anti = args.limit_anti or 15

    stages = {
        "verify": stage_verify, "calscore": stage_calscore, "score": stage_score,
        "b0": stage_b0, "calibrate": stage_calibrate, "smoke": stage_smoke,
        "e2e": stage_e2e, "gate-eval": stage_gate_eval, "analyze": stage_analyze,
        "compare": stage_compare,
    }
    if args.stage == "all":
        rc = 0
        chain = ("verify", "calscore", "score", "b0", "calibrate", "smoke",
                 "gate-eval")
        for name in chain:
            log(f"=== zh stage {name} ===")
            rc |= stages[name](args)
            if rc:
                break
        if rc == 0:
            log("=== zh stage e2e (per seed) ===")
            all_seeds = args.seeds
            for seed in all_seeds:
                args.seeds = [seed]
                rc |= stage_e2e(args)
                if rc:
                    break
            args.seeds = all_seeds
        if rc == 0:
            log("=== zh stage analyze ===")
            rc |= stage_analyze(args)
        return rc
    return stages[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())