"""WS7 homophone-stress experiment runner (plan S3-S7, EN + zh).

Implements docs/WS7_HOMOPHONE_STRESS_PLAN.md steps S3-S7 on the v2.0
core protocol: 6 arms (no_gate / always_boost / car_word / car_utt /
jepa_word / jepa_utt), seeds 20261221-22-23, deploy FPR 1%, alpha_gate
4.0 -- but the bias lists are the S1/S2 TIERED HOMOPHONE distractor sets
(EN P0/P1/P2, zh T1/T2/T3, ≤20/target, 1:1 balanced, substring-filtered)
instead of random-pool draws.

Honest framing (plan §0/§3): this is a precision/false-accept BOUNDARY
characterization under phonetic-identity stress, NOT a recall-improvement
claim. The thesis under test: the calibrated gate should KNOW what it
cannot separate (acoustically identical candidates) and output calibrated
probabilities, while the heuristic CAR gate's scores are uncalibrated.

S4 decision (no retraining, recalibration YES -- see docs/WS7 results):
the ≤20-distractor regime is within the existing machinery's range (the
v2 hybrid calibration is exactly query + 20 distractors; disc-head
candidate scores are candidate-count invariant), and WS7 distractor words
never occur in training audio, so retraining cannot give them trained
text-tower embeddings. What IS required: refit the gate calibration on a
WS7-matched homophone calibration split (gate/pivot words + their
homophone distractors, variable k ≤ 20), because the candidate
distribution shifted from random-pool to homophone.

Language deltas mirror run_v2_core.py (EN) / run_v2_zh.py (zh):
vocab/g2p/tokenizer, window priors (ZH_MS_PER_SYLLABLE /
ZH_FRAMES_PER_SYLLABLE), CER metrics, native zh caches.

zh CAR templates: the v2 zh template cache (4-voice mean) covers only
the 2,500-word base pool; the WS7 distractor set (13k unique words) is
not renderable via edge-tts at that scale, so ALL ws7 zh words (targets
+ distractors) get ONE consistent single-voice (piper zh_CN-huayan)
template cache (car_templates_ws7_zh.npz) -- internally consistent
within the condition, targets and distractors alike. EN reuses the
base+ext 4-voice caches (100% coverage, WS2 precedent).

Usage (server, GPU1 only):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws7_homophone.py \
        --lang en --stage all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import pivot_protocol as pp
import run_pivot_e2e as rpe
import scoring
import ws7_condition as ws7c
from common import DATA_DIR, OUT_DIR, log
from run_e2e import make_nm_map
from run_v2_core import (
    ALPHA_GATE_DEFAULT,
    ARMS,
    DEPLOY_FPR,
    GATED_ARMS,
    KEY_METRICS,
    SEEDS_DEFAULT,
    load_json,
    save_json,
)

WS7_DIR = OUT_DIR / "ws7_homophone"
COND_DIR = WS7_DIR / "condition"
CACHE_ROOT = WS7_DIR / "cache"
RESULTS_DIR = WS7_DIR / "results"

TIER_ORDER = {"en": ("target", "P0", "P1", "P2"),
              "zh": ("target", "T1", "T2", "T3")}
TIER_KEYS_EN = ("P0", "P1", "P2")
TIER_KEYS_ZH = ("T1", "T2", "T3")

# Metrics aggregated across seeds (standard v2 keys + WS7 extras).
KEY_METRICS_WS7 = KEY_METRICS + (
    "fa_item_any", "fa_item_target", "fa_cand_target",
    "best_f1_disc", "best_f1_car", "recall_h_disc", "recall_h_car",
    "inject_rate_anti", "gate_p_mean_anti",
)


# ---------------------------------------------------------------------------
# paths / language config
# ---------------------------------------------------------------------------

def _cache_dir(lang: str) -> Path:
    d = CACHE_ROOT / lang
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_path(lang: str, name: str) -> Path:
    return _cache_dir(lang) / name


def _cond_path(lang: str, seed: int) -> Path:
    return COND_DIR / lang / f"ws7_condition_s{seed}.json"


def _results_dir(lang: str) -> Path:
    d = RESULTS_DIR / lang
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lang_cfg(lang: str) -> dict:
    """Per-language asset paths + window priors (mirrors v2 core/zh)."""
    if lang == "en":
        return {
            "vocab_path": DATA_DIR / "vocab" / "vocab.json",
            "inserted_root": DATA_DIR / "inserted",
            "ckpt": OUT_DIR / "verifier_p1_improved",
            "ms_per_phoneme": None,          # EN phoneme-scale prior
            "frames_per_unit": None,         # 7 (EN phoneme scale)
            "tpl_cache": None,               # base+ext merge in build_ctx
            "seg_pool": "test",
        }
    import zh_lang

    return {
        "vocab_path": DATA_DIR / "vocab" / "vocab_zh_nm.json",
        "inserted_root": DATA_DIR / "inserted_zh",
        "ckpt": OUT_DIR / "verifier_zh_p1",
        "ms_per_phoneme": zh_lang.ZH_MS_PER_SYLLABLE,
        "frames_per_unit": zh_lang.ZH_FRAMES_PER_SYLLABLE,
        "tpl_cache": DATA_DIR / "car_templates_ws7_zh.npz",
        "seg_pool": "aishell_test",
    }


# ---------------------------------------------------------------------------
# shared context
# ---------------------------------------------------------------------------

def build_ctx_ws7(args: argparse.Namespace, need_model: bool = True,
                  need_asr: bool = True,
                  need_templates: bool = True) -> dict:
    """Load every shared WS7 asset for one language.

    Args:
        args: Parsed CLI args (lang, checkpoint_dir).
        need_model: Load the verifier (disc-head) model.
        need_asr: Load frozen Whisper.
        need_templates: Load the CAR template caches (CPU-only stages
            such as ``build`` skip this).

    Returns:
        Context dict shared by the stage functions.

    Raises:
        RuntimeError: When a required checkpoint/template cache is missing.
    """
    import car_baseline

    lang = args.lang
    cfg = _lang_cfg(lang)
    device, gpu_name = common.get_device()
    log(f"device: {gpu_name} | lang: {lang}")
    vocab = common.read_json(cfg["vocab_path"])
    if lang == "en":
        from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

        cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
        g2p = make_en_g2p(cmu)
        from prever_bias.models.text_tower import build_vocab

        words = sorted(
            set(vocab["core"]) | set(vocab["distractors"])
            | {w for ws in vocab.get("nm_variants", {}).values() for w in ws}
        )
        phoneme_vocab, char_vocab = build_vocab(words, g2p_fn=g2p)
    else:
        import zh_lang
        from train_verifier_zh import build_zh_vocab

        g2p = zh_lang.zh_g2p
        phoneme_vocab, char_vocab = build_zh_vocab(vocab)

    pos_waves, pos_items = scoring.load_set("e2e_pos", root=cfg["inserted_root"])
    anti_waves, anti_items = scoring.load_set("e2e_anti", root=cfg["inserted_root"])
    log(f"{lang} e2e sets: pos={len(pos_items)} anti={len(anti_items)}")

    # corrected references (EN token-insertion / zh span-based)
    if lang == "en":
        seg_durations = pp.load_seg_durations(DATA_DIR, "test")
        pos_refs = [
            pp.build_spoken_reference(it, seg_durations,
                                      audio_dur_s=float(len(w)) / 16000.0)
            for it, w in zip(pos_items, pos_waves)
        ]
        pos_spans: list = [[] for _ in pos_items]
        from whisper_asr import tokenize_words

        anti_refs = [tokenize_words(it["text"]) for it in anti_items]
    else:
        import zh_lang

        with open(DATA_DIR / "segments" / "aishell_test.json",
                  encoding="utf-8") as f:
            seg_metas = json.load(f)
        seg_durations = {str(m["id"]): float(m.get("duration_s", 0.0))
                         for m in seg_metas}
        ref_spans = [
            zh_lang.build_spoken_reference_zh(
                it, seg_durations, audio_dur_s=float(len(w)) / 16000.0)
            for it, w in zip(pos_items, pos_waves)
        ]
        pos_refs = [r for r, _s in ref_spans]
        pos_spans = [s for _r, s in ref_spans]
        anti_refs = [zh_lang.tokenize_zh(it["text"]) for it in anti_items]

    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else cfg["ckpt"]
    model = None
    if need_model:
        from prever_bias.training.train_verifier import (
            VerifierConfig, load_checkpoint,
        )

        if not (ckpt_dir / "checkpoint.pt").exists():
            raise RuntimeError(f"verifier checkpoint missing: {ckpt_dir}")
        vcfg = VerifierConfig.from_dict(
            common.read_json(ckpt_dir / "history.json")["config"])
        vcfg.n_phonemes = len(phoneme_vocab)
        vcfg.n_chars = len(char_vocab)
        model = load_checkpoint(ckpt_dir / "checkpoint.pt", vcfg, device=device)
        model.eval()
        log(f"verifier checkpoint: {ckpt_dir}")
    frontend = scoring.make_frontend()

    # CAR templates (lang-specific provenance; see module docstring)
    templates: dict = {}
    if need_templates:
        if lang == "en":
            templates = car_baseline.build_templates_seq(
                sorted(set(vocab["core"]) | set(vocab["distractors"])),
                voices=["piper:en_US-lessac-high", "piper:en_US-ryan-medium",
                        "piper:en_US-amy-medium", "piper:en_US-danny-low"],
                frontend=frontend,
                cache_path=DATA_DIR / "car_templates_e2e_seq.npz",
            )
            ext_path = DATA_DIR / "car_templates_e2e_seq_ext.npz"
            if ext_path.exists():
                ext_blob = np.load(ext_path, allow_pickle=True)
                templates = {
                    **templates,
                    **{str(w): ext_blob[f"seq_{i}"]
                       for i, w in enumerate(ext_blob["words"])},
                }
                log(f"merged rare_extra CAR templates: {len(ext_blob['words'])} words")
        else:
            tpl_path = cfg["tpl_cache"]
            if not tpl_path.exists():
                raise RuntimeError(
                    f"WS7 zh template cache missing: {tpl_path} "
                    f"(run --stage templates first)")
            blob = np.load(tpl_path, allow_pickle=True)
            templates = {str(w): blob[f"seq_{i}"]
                         for i, w in enumerate(blob["words"])}
            log(f"WS7 zh templates (huayan single-voice): {len(templates)} words")

    asr = None
    if need_asr:
        from whisper_asr import WhisperASR

        asr = WhisperASR(common.REPO_ROOT / "models" / "whisper-large-v3",
                         device=device)

    cal_waves, cal_items = scoring.load_set("pivot_cal", root=cfg["inserted_root"])
    ws7_records, ws7_meta = ws7c.load_ws7(lang)
    ws7_map = ws7c.target_dist_map(ws7_records)

    return {
        "lang": lang, "cfg": cfg, "device": device, "gpu_name": gpu_name,
        "vocab": vocab, "g2p": g2p,
        "phoneme_vocab": phoneme_vocab, "char_vocab": char_vocab,
        "pos_waves": pos_waves, "pos_items": pos_items,
        "anti_waves": anti_waves, "anti_items": anti_items,
        "pos_refs": pos_refs, "pos_spans": pos_spans, "anti_refs": anti_refs,
        "model": model, "frontend": frontend, "templates": templates,
        "asr": asr, "ckpt_dir": str(ckpt_dir), "tag": args.tag,
        "cal_waves": cal_waves, "cal_items": cal_items,
        "ws7_map": ws7_map, "ws7_meta": ws7_meta,
    }


# ---------------------------------------------------------------------------
# condition (S3)
# ---------------------------------------------------------------------------

def get_condition(lang: str, seed: int, ctx: dict, no_cache: bool = False) -> dict:
    """Load (or build+cache) the per-seed WS7 condition.

    Args:
        lang: ``en`` or ``zh``.
        seed: Run seed.
        ctx: Shared context (vocab / e2e sets / ws7 map).
        no_cache: Rebuild even when the cache exists.

    Returns:
        The condition dict from :func:`ws7_condition.build_ws7_condition`.
    """
    path = _cond_path(lang, seed)
    if path.exists() and not no_cache:
        return load_json(path)
    cfg = ctx["cfg"]
    cond_words = ws7c.e2e_condition_words(ctx["vocab"], lang)
    bg_pool_ids = ws7c.load_bg_pool_ids(lang)
    cond = ws7c.build_ws7_condition(
        lang, seed, ctx["ws7_map"], ctx["pos_items"], ctx["anti_items"],
        cond_words, bg_pool_ids=bg_pool_ids,
    )
    save_json(path, cond)
    log(f"{lang} s{seed}: condition built -> {path.name} "
        f"(pos={cond['stats']['n_pos']} anti={cond['stats']['n_anti']})")
    return cond


def ws7_nm_map(vocab: dict, bias_pos: list, bias_anti: list) -> dict:
    """nm_map for WS7 bias lists (v2 convention + s3 near-miss fix-up)."""
    nm_map = make_nm_map(vocab, bias_pos + bias_anti)
    distractors = vocab["distractors"]
    for bl in bias_pos + bias_anti:
        bl_set = set(bl)
        for w in bl:
            if nm_map.get(w) in bl_set:
                alt = next((d for d in distractors if d != w and d not in bl_set), w)
                nm_map[w] = alt
    return nm_map


def _score_lang(rpe_mod, ctx: dict, waves: list, lists: list, nm_map: dict,
                seed_base: int):
    """Disc + CAR sliding scores with the language window priors."""
    cfg = ctx["cfg"]
    disc, ra = rpe_mod.score_words_sliding(
        ctx["model"], waves, lists, nm_map, ctx["frontend"],
        ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
        seed_base=seed_base,
        **({"ms_per_phoneme": cfg["ms_per_phoneme"]}
           if cfg["ms_per_phoneme"] else {}),
    )
    car = rpe_mod.car_scores_sliding(
        waves, lists, ctx["templates"], ctx["frontend"], ctx["g2p"],
        **({"frames_per_unit": cfg["frames_per_unit"]}
           if cfg["frames_per_unit"] else {}),
    )
    return disc, car


def get_e2e_scores_ws7(lang: str, seed: int, set_name: str, cond: dict,
                       ctx: dict, no_cache: bool = False):
    """Load (or compute+cache) disc/CAR scores for one condition set.

    Args:
        lang: ``en`` or ``zh``.
        seed: Run seed (disc scoring RNG base = seed + 31, v2 convention).
        set_name: ``pos`` or ``anti``.
        cond: The condition dict (bias lists + wave indices).
        ctx: Shared context.
        no_cache: Recompute even when the cache exists.

    Returns:
        Tuple (disc_rows, car_rows) aligned with the condition's bias lists.
    """
    path = _cache_path(lang, f"e2e_scores_s{seed}_{set_name}.json")
    if path.exists() and not no_cache:
        blob = load_json(path)
        return ([np.asarray(x) for x in blob["disc"]],
                [np.asarray(x) for x in blob["car"]])
    waves_full = ctx["pos_waves"] if set_name == "pos" else ctx["anti_waves"]
    idx = cond["pos_wave_idx"] if set_name == "pos" else cond["anti_wave_idx"]
    waves = [waves_full[i] for i in idx]
    lists = cond["bias_pos"] if set_name == "pos" else cond["bias_anti"]
    nm_map = ws7_nm_map(ctx["vocab"], cond["bias_pos"], cond["bias_anti"])
    log(f"{lang} s{seed}: scoring {set_name} ({len(waves)} items x "
        f"~{np.mean([len(l) for l in lists]):.1f} cands)...")
    disc, car = _score_lang(rpe, ctx, waves, lists, nm_map, seed + 31)
    save_json(path, {"disc": [x.tolist() for x in disc],
                     "car": [x.tolist() for x in car]})
    log(f"{lang} s{seed}: {set_name} gate scores cached")
    return disc, car


# ---------------------------------------------------------------------------
# calibration (S4: recalibration on the homophone split)
# ---------------------------------------------------------------------------

def get_cal_blob(lang: str, ctx: dict, no_cache: bool = False) -> dict:
    """Score (or load cached) the WS7 homophone calibration split.

    Candidate lists come from :func:`ws7_condition.build_ws7_cal_lists`
    (seed-stable, CAL_SEED); disc scoring uses seed_base=901 (the v2
    hybrid convention). Labels: query positive on present items, zero
    on absent items; distractors always negative (v2 hybrid semantics).

    Args:
        lang: ``en`` or ``zh``.
        ctx: Shared context (cal_waves / cal_items / model ...).
        no_cache: Recompute even when the cache exists.

    Returns:
        Dict with ``cand_words``, ``classes``, ``labels``, ``disc``,
        ``car``, ``k_dist``.

    Raises:
        RuntimeError: When the model is needed but not loaded.
    """
    path = _cache_path(lang, "cal_scores_ws7.json")
    if path.exists() and not no_cache:
        return load_json(path)
    if ctx.get("model") is None:
        raise RuntimeError("calibration cache missing and no model loaded")
    idx, cand, labels = ws7c.build_ws7_cal_lists(ctx["cal_items"], ctx["ws7_map"])
    waves = [ctx["cal_waves"][i] for i in idx]
    classes = [str(ctx["cal_items"][i].get("class")) for i in idx]
    log(f"{lang} cal: scoring {len(cand)} items x "
        f"~{np.mean([len(c) for c in cand]):.1f} cands (homophone split)...")
    nm_cal = make_nm_map(ctx["vocab"], [[it["word"]] for it in ctx["cal_items"]])
    disc, _ra = _score_lang(rpe, ctx, waves, cand, nm_cal, 901)
    car = _score_lang(rpe, ctx, waves, cand, nm_cal, 901)[1]
    blob = {
        "lang": lang, "cal_seed": ws7c.CAL_SEED,
        "cand_words": cand, "classes": classes, "labels": labels,
        "disc": [x.tolist() for x in disc],
        "car": [x.tolist() for x in car],
        "k_dist": sorted(Counter(len(c) - 1 for c in cand).items()),
    }
    save_json(path, blob)
    log(f"{lang} cal: cached -> {path.name}")
    return blob


def _utt_rows(rows: list) -> np.ndarray:
    """Per-item max statistic over candidate rows (-inf for empty)."""
    out = np.full(len(rows), -np.inf)
    for i, r in enumerate(rows):
        if len(r):
            out[i] = float(np.max(np.asarray(r, dtype=np.float64)))
    return out


def _word_labels(classes: list, cand: list) -> np.ndarray:
    """Candidate-level labels: query positive iff class==present."""
    return np.asarray([
        (1 if classes[i] == "present" else 0) if j == 0 else 0
        for i in range(len(cand)) for j in range(len(cand[i]))
    ])


def fit_ws7_gates(blob: dict, target_fprs: tuple) -> dict:
    """Fit every gate's calibration on the WS7 homophone split.

    Word-level gates: candidate-level pooled scores (query vs
    homophone distractors). Utterance-level gates: POOLED VARIABLE-K
    utt-max statistic (the WS7 deployment candidate count varies per
    item, 1-21; the v2 per-N protocol does not apply -- one threshold
    on the pooled statistic mirrors the deployment k-distribution).

    Args:
        blob: The calibration blob from :func:`get_cal_blob`.
        target_fprs: Target FPRs to report operating points for.

    Returns:
        Dict with gate summaries + ``_fit`` calibrators + thresholds.
    """
    from prever_bias.models.calibrator import (
        CalibratedGate, GateConfig, IsotonicCalibrator,
    )

    from prever_bias.eval.verifier_eval import fpr_at_tpr

    classes = blob["classes"]
    cand = blob["cand_words"]
    lab_word = _word_labels(classes, cand)
    gates: dict = {"_fit": {}}
    for name, which in (("jepa_word", "disc"), ("car_word", "car")):
        s = np.asarray([v for row in blob[which] for v in row])
        fit = rpe.fit_calibration(s, lab_word, list(target_fprs))
        gates[name] = {k: v for k, v in fit.items() if "calibrator" not in k}
        gates[name]["fpr_at_95tpr"] = round(
            float(fpr_at_tpr(s, lab_word, 0.95)), 4)
        gates[name]["reliability"] = _reliability_bins(
            fit["calibrator_iso"], s, lab_word)
        gates["_fit"][name] = fit
    # CAR word deployment threshold: target-FPR quantile of the SAME
    # homophone negative pool (condition alignment, v2 convention).
    car_neg = np.asarray([
        v for i, row in enumerate(blob["car"]) for j, v in enumerate(row)
        if not (classes[i] == "present" and j == 0)
    ])
    gates["car_word"]["deploy_threshold_raw"] = {
        str(a): float(np.quantile(car_neg, 1.0 - a)) for a in target_fprs
    }
    # utterance-level: pooled variable-k statistic
    utt_disc = _utt_rows([np.asarray(r) for r in blob["disc"]])
    utt_car = _utt_rows([np.asarray(r) for r in blob["car"]])
    labels = np.asarray([1 if c == "present" else 0 for c in classes])
    for gate_name, stat in (("jepa", utt_disc), ("car", utt_car)):
        fin = np.isfinite(stat)
        fit = rpe.fit_calibration(stat[fin], labels[fin], list(target_fprs))
        t, tpr, fpr = pp.threshold_at_fpr(stat[fin], labels[fin],
                                          target_fprs[0])
        gates[f"{gate_name}_utt"] = {
            k: v for k, v in fit.items() if "calibrator" not in k
        }
        gates[f"{gate_name}_utt"]["fpr_at_95tpr"] = round(
            float(fpr_at_tpr(stat[fin], labels[fin], 0.95)), 4)
        gates[f"{gate_name}_utt"]["reliability"] = _reliability_bins(
            fit["calibrator_iso"], stat[fin], labels[fin])
        gates[f"{gate_name}_utt"]["deploy_threshold_raw_pooled_variable_k"] = \
            float(t)
        gates[f"{gate_name}_utt"]["deploy_op"] = {
            "threshold_raw": float(t), "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
        }
        gates["_fit"][f"{gate_name}_utt"] = fit
    # word-level JEPA: CalibratedGate P(present) semantics
    s_word = np.asarray([v for row in blob["disc"] for v in row])
    word_gate = CalibratedGate(
        calibrator=IsotonicCalibrator(),
        config=GateConfig(target_fpr=target_fprs[0]),
    )
    word_gate.fit(s_word, lab_word)
    gates["_fit"]["jepa_word_gate"] = word_gate
    gates["meta"] = {
        "n_cal_items": len(cand),
        "k_dist": blob.get("k_dist"),
        "utt_calibration": "pooled variable-k (WS7 deployment k varies 1-21)",
    }
    return gates


def _reliability_bins(calibrator, scores: np.ndarray, labels: np.ndarray,
                      n_bins: int = 10) -> list:
    """Reliability-diagram bins (mean predicted P vs empirical frequency)."""
    probs = np.asarray(calibrator.predict(scores), dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    out = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs > lo) & (probs <= hi) if lo > 0 \
            else (probs >= lo) & (probs <= hi)
        if not mask.any():
            continue
        out.append({
            "bin_center": round(float((lo + hi) / 2), 3),
            "mean_p": round(float(probs[mask].mean()), 4),
            "frac_pos": round(float(labels[mask].mean()), 4),
            "count": int(mask.sum()),
        })
    return out


def resolve_thresholds(gates: dict, deploy_fpr: float = DEPLOY_FPR) -> dict:
    """Extract the deployment thresholds from the fitted WS7 gates.

    Args:
        gates: Output of :func:`fit_ws7_gates`.
        deploy_fpr: Deployment target false-accept rate.

    Returns:
        Dict with ``car_word`` / ``car_utt`` / ``jepa_utt`` raw
        thresholds + the fitted ``jepa_word_gate`` CalibratedGate.
    """
    return {
        "car_word": gates["car_word"]["deploy_threshold_raw"][str(deploy_fpr)],
        "car_utt": gates["car_utt"]
        ["deploy_threshold_raw_pooled_variable_k"],
        "jepa_utt": gates["jepa_utt"]
        ["deploy_threshold_raw_pooled_variable_k"],
        "jepa_word_gate": gates["_fit"]["jepa_word_gate"],
    }


def ws7_injection_lists(arm: str, disc_rows: list, car_rows: list,
                        bias_lists: list, thr: dict) -> list:
    """Per-item injected word lists for one WS7 arm (v2 decision rules).

    Args:
        arm: Arm name (one of :data:`ARMS`).
        disc_rows: Per-item disc-head candidate scores.
        car_rows: Per-item CAR candidate scores.
        bias_lists: Per-item candidate word lists ([target] first).
        thr: Deployment thresholds from :func:`resolve_thresholds`.

    Returns:
        Per-item injected word lists (aligned with ``bias_lists``).

    Raises:
        KeyError: When the arm is unknown.
    """
    if arm == "no_gate":
        return [[] for _ in bias_lists]
    if arm == "always_boost":
        return [list(bl) for bl in bias_lists]
    if arm == "car_word_gate":
        t = thr["car_word"]
        return [[w for w, s in zip(bl, np.asarray(row, dtype=np.float64).tolist())
                 if s >= t] for bl, row in zip(bias_lists, car_rows)]
    if arm == "car_utt_gate":
        t = thr["car_utt"]
        utt = _utt_rows(car_rows)
        return [list(bl) if (np.isfinite(u) and u >= t) else []
                for bl, u in zip(bias_lists, utt)]
    if arm == "jepa_utt_gate":
        t = thr["jepa_utt"]
        utt = _utt_rows(disc_rows)
        return [list(bl) if (np.isfinite(u) and u >= t) else []
                for bl, u in zip(bias_lists, utt)]
    if arm == "jepa_word_gate":
        gate = thr["jepa_word_gate"]
        injected = []
        for row, bl in zip(disc_rows, bias_lists):
            if len(row) == 0:
                injected.append([])
                continue
            keep = gate.verify(np.asarray(row, dtype=np.float64))
            injected.append([w for w, k in zip(bl, keep.tolist()) if k])
        return injected
    raise KeyError(f"unknown arm: {arm}")


# ---------------------------------------------------------------------------
# WS7 tier metrics (S6): tiered FA / Best-F1 separability / Recall_H
# ---------------------------------------------------------------------------

def _fa_word(lang: str, w: str, hyp: list, ref: list) -> bool:
    """False-accept check for one bias word (EN token / zh substring)."""
    if lang == "en":
        wc = w.lower()
        hyp_cf = [t.lower() for t in hyp]
        ref_cf = Counter(t.lower() for t in ref)
        return wc in hyp_cf and ref_cf.get(wc, 0) == 0
    from zh_lang import _count_subseq

    return (_count_subseq(hyp, list(w)) > 0
            and _count_subseq(ref, list(w)) == 0)


def ws7_tier_decode_fa(lang: str, hyps: list, refs: list, bias_lists: list,
                       tiers: list) -> dict:
    """Decode-level tiered false-accept on the anti set.

    A bias word is falsely accepted when it occurs in the hypothesis
    although the (base-text) reference does not contain it -- the Zhao
    2019 per-item check, generalized per tier. The target word is
    tracked as its own class.

    Args:
        lang: ``en`` or ``zh``.
        hyps: Anti hypothesis token lists.
        refs: Anti reference token lists (base text).
        bias_lists: Per-item bias lists ([target] first).
        tiers: Per-item tier labels (aligned with bias_lists[1:]).

    Returns:
        Dict with per-tier item-level + candidate-level FA rates, the
        overall per-item any-FA rate, and per-item FA vectors.
    """
    tier_keys = TIER_ORDER[lang][1:]
    n_items = len(bias_lists)
    item_fa = {t: 0 for t in tier_keys}
    item_fa_target = 0
    cand_fa = {t: 0 for t in tier_keys}
    cand_tot = {t: 0 for t in tier_keys}
    cand_fa_target = 0
    any_fa = 0
    per_item = []
    for hyp, ref, bl, tr in zip(hyps, refs, bias_lists, tiers):
        fa_this = False
        item_has = {t: False for t in tier_keys}
        for j, w in enumerate(bl):
            fa = _fa_word(lang, w, hyp, ref)
            if j == 0:
                cand_tot["target"] = cand_tot.get("target", 0) + 1
                if fa:
                    cand_fa_target += 1
                    item_fa_target += 1
                    fa_this = True
            else:
                t = tr[j - 1]
                cand_tot[t] = cand_tot.get(t, 0) + 1
                if fa:
                    cand_fa[t] = cand_fa.get(t, 0) + 1
                    item_has[t] = True
                    fa_this = True
        for t in tier_keys:
            if item_has[t]:
                item_fa[t] += 1
        if fa_this:
            any_fa += 1
        per_item.append(1.0 if fa_this else 0.0)
    return {
        "n_anti": n_items,
        "fa_item_any": round(any_fa / max(1, n_items), 4),
        "fa_item_target": round(item_fa_target / max(1, n_items), 4),
        "fa_cand_target": round(cand_fa_target / max(1, sum(cand_tot.values())), 4)
        if sum(cand_tot.values()) else 0.0,
        "fa_item_by_tier": {t: round(item_fa[t] / max(1, n_items), 4)
                            for t in tier_keys},
        "fa_cand_by_tier": {
            t: round(cand_fa[t] / cand_tot[t], 4) if cand_tot.get(t) else None
            for t in tier_keys},
        "fa_cand_counts": {t: cand_tot.get(t, 0) for t in tier_keys},
        "per_item": per_item,
    }


def ws7_tier_inject_fa(injected: list, bias_lists: list, tiers: list) -> dict:
    """Injection-level tiered false-accept on the anti set (gated arms).

    Args:
        injected: Per-item injected word lists.
        bias_lists: Per-item bias lists ([target] first).
        tiers: Per-item tier labels (aligned with bias_lists[1:]).

    Returns:
        Dict with per-tier injected/total candidate rates, the target
        injection rate, and the per-item any-injection rate.
    """
    inj_by_tier: dict = {}
    tot_by_tier: dict = {}
    inj_target = tot_target = 0
    any_inj = 0
    for inj, bl, tr in zip(injected, bias_lists, tiers):
        inj_set = {w.lower() for w in inj}  # CJK .lower() is a no-op
        if inj:
            any_inj += 1
        if bl and bl[0].lower() in inj_set:
            inj_target += 1
        tot_target += 1
        for j, w in enumerate(bl):
            if j == 0:
                continue
            t = tr[j - 1]
            tot_by_tier[t] = tot_by_tier.get(t, 0) + 1
            if w.lower() in inj_set:
                inj_by_tier[t] = inj_by_tier.get(t, 0) + 1
    n = len(bias_lists)
    return {
        "inject_rate_anti": round(any_inj / max(1, n), 4),
        "inject_target": round(inj_target / max(1, tot_target), 4),
        "inject_by_tier": {
            t: round(inj_by_tier.get(t, 0) / tot_by_tier[t], 4)
            if tot_by_tier.get(t) else None
            for t in sorted(tot_by_tier)},
    }


def _best_f1_one(pos_score: float, neg_scores: list) -> float:
    """Best-F1 for separating one positive from a list of negatives.

    Sweeps every candidate threshold (the unique score values): accept
    the positive and all negatives >= threshold; F1 of the accept set;
    return the maximum. Cheap for the WS7 candidate counts (<= 21).
    """
    if not neg_scores:
        return 0.0
    negs = np.asarray(neg_scores, dtype=np.float64)
    best = 0.0
    for thr in np.unique(np.concatenate([[float(pos_score)], negs])):
        tp = 1.0 if pos_score >= thr else 0.0
        fp = float((negs >= thr).sum())
        if tp + fp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp  # a single positive
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        best = max(best, f1)
    return best


def ws7_pos_separability(disc_rows: list, car_rows: list, bias_lists: list,
                         tiers: list, n_perm: int = 100,
                         rng_seed: int = 0) -> dict:
    """Pos-side separability + Recall_H analogue (VISH / BR-ASR analogues).

    Per pos item the target is the spoken word and the homophone
    distractors are unspoken: Best-F1 = the best threshold F1 separating
    target from distractors on the gate score (VISH Best-F1 analogue);
    Recall_H analogue = the target outranking ALL distractors (top-1
    rate). Reported overall and per distractor tier (the tiered
    separability is the RC1 boundary check: acoustically identical
    candidates should sit at/near chance). The permutation null gives
    the chance level: for each item a random score is nominated as the
    pseudo-positive and the rest are the negatives -- the Best-F1
    achievable by chance given the item's score configuration.

    Args:
        disc_rows: Per-item disc-head candidate scores.
        car_rows: Per-item CAR candidate scores.
        bias_lists: Per-item bias lists ([target] first).
        tiers: Per-item tier labels (aligned with bias_lists[1:]).
        n_perm: Permutation-null samples per item (0 disables).
        rng_seed: Null-permutation RNG seed (per-seed determinism).

    Returns:
        Dict with mean Best-F1 / Recall_H (disc + CAR), the permutation
        null, per-tier variants, and the per-item vectors.
    """
    tier_keys = sorted({t for tr in tiers for t in tr})
    bf_disc, bf_car, rh_disc, rh_car = [], [], [], []
    bf_disc_t = {t: [] for t in tier_keys}
    bf_car_t = {t: [] for t in tier_keys}
    rh_disc_t = {t: [] for t in tier_keys}
    rh_car_t = {t: [] for t in tier_keys}
    for row_d, row_c, bl, tr in zip(disc_rows, car_rows, bias_lists, tiers):
        s_d = np.asarray(row_d, dtype=np.float64)
        s_c = np.asarray(row_c, dtype=np.float64)
        if len(s_d) < 2:
            continue
        t_d, t_c = s_d[0], s_c[0]
        d_d, d_c = s_d[1:], s_c[1:]
        bf_disc.append(_best_f1_one(t_d, d_d.tolist()))
        bf_car.append(_best_f1_one(t_c, d_c.tolist()))
        rh_disc.append(1.0 if t_d > d_d.max() else 0.0)
        rh_car.append(1.0 if t_c > d_c.max() else 0.0)
        for t in tier_keys:
            # d_d/d_c are distractor-only slices (s[1:]): tier j maps to
            # index j (no target offset -- the target was already dropped)
            idx = [j for j, tt in enumerate(tr) if tt == t]
            if not idx:
                continue
            bf_disc_t[t].append(_best_f1_one(t_d, d_d[idx].tolist()))
            bf_car_t[t].append(_best_f1_one(t_c, d_c[idx].tolist()))
            sub_d = d_d[idx]
            sub_c = d_c[idx]
            rh_disc_t[t].append(1.0 if t_d > sub_d.max() else 0.0)
            rh_car_t[t].append(1.0 if t_c > sub_c.max() else 0.0)
    # permutation null (chance level of Best-F1 given the score configs)
    null_vals: list = []
    if n_perm > 0:
        rng_null = np.random.default_rng(rng_seed)
        for row_d in disc_rows:
            s_d = np.asarray(row_d, dtype=np.float64)
            if len(s_d) < 2:
                continue
            item_nulls = []
            for _ in range(n_perm):
                i = int(rng_null.integers(len(s_d)))
                others = np.delete(s_d, i)
                item_nulls.append(_best_f1_one(float(s_d[i]), others.tolist()))
            null_vals.append(float(np.mean(item_nulls)))
    m = lambda xs: round(float(np.mean(xs)), 4) if xs else None  # noqa: E731
    return {
        "n_pos": len(bf_disc),
        "best_f1_null": m(null_vals),
        "best_f1_null_sd": round(float(np.std(null_vals)), 4) if null_vals else None,
        "best_f1_disc": m(bf_disc), "best_f1_car": m(bf_car),
        "recall_h_disc": m(rh_disc), "recall_h_car": m(rh_car),
        "best_f1_disc_by_tier": {t: m(v) for t, v in bf_disc_t.items()},
        "best_f1_car_by_tier": {t: m(v) for t, v in bf_car_t.items()},
        "recall_h_disc_by_tier": {t: m(v) for t, v in rh_disc_t.items()},
        "recall_h_car_by_tier": {t: m(v) for t, v in rh_car_t.items()},
        "per_item": {"bf_disc": bf_disc, "bf_car": bf_car,
                     "rh_disc": rh_disc, "rh_car": rh_car},
    }


def ws7_gate_probs_anti(disc_rows: list, bias_lists: list, tiers: list,
                        word_gate) -> dict:
    """Deployment-side calibrated probabilities vs tiers (thesis check).

    Applies the fitted jepa_word CalibratedGate's isotonic calibrator to
    the e2e anti candidate scores and reports the mean P(present) per
    tier (the gate's calibrated belief that an unspoken homophone is
    present) alongside the tier's candidate counts.

    Args:
        disc_rows: Per-item anti disc-head candidate scores.
        bias_lists: Per-item anti bias lists ([target] first).
        tiers: Per-item tier labels.
        word_gate: Fitted CalibratedGate (jepa_word).

    Returns:
        Dict with mean/min/max P(present) overall + per tier, and the
        target-word probability stats.
    """
    all_p, tgt_p = [], []
    p_by_tier: dict = {}
    for row, bl, tr in zip(disc_rows, bias_lists, tiers):
        if len(row) == 0:
            continue
        s = np.asarray(row, dtype=np.float64)
        p = np.asarray(word_gate.predict_proba(s), dtype=np.float64)
        all_p.extend(p.tolist())
        tgt_p.append(float(p[0]))
        for j, t in enumerate(tr):
            p_by_tier.setdefault(t, []).append(float(p[j + 1]))
    m = lambda xs: round(float(np.mean(xs)), 4) if xs else None  # noqa: E731
    return {
        "p_mean_all": m(all_p), "p_min_all": round(float(np.min(all_p)), 4)
        if all_p else None, "p_max_all": round(float(np.max(all_p)), 4)
        if all_p else None,
        "p_mean_target": m(tgt_p),
        "p_mean_by_tier": {t: m(v) for t, v in sorted(p_by_tier.items())},
        "p_count_by_tier": {t: len(v) for t, v in sorted(p_by_tier.items())},
    }

# ---------------------------------------------------------------------------
# stage: templates (S3 prep -- CAR template coverage / zh WS7 template build)
# ---------------------------------------------------------------------------

# Per-worker process state for the zh template Pool (module level so the
# worker functions are picklable -- the ws2_build_ext_templates pattern).
_TPL_W: dict = {}


def _tpl_init() -> None:
    """Build the shared frontend + piper backend once per worker process."""
    import scoring
    from tts_backend import make_backend

    _TPL_W["frontend"] = scoring.make_frontend()
    _TPL_W["backend"] = make_backend("piper:zh_CN-huayan-medium",
                                     DATA_DIR / "tts_cache_zh",
                                     DATA_DIR / "piper_models")


def _tpl_one(w: str):
    """Synthesize + template one zh word (worker function).

    Args:
        w: The word to render.

    Returns:
        (word, template) with template shape (n_mels, 40); template None
        when the render failed (counted and logged by the caller).
    """
    import car_baseline
    import torch

    try:
        wav = _TPL_W["backend"].synthesize(w)
        mel = _TPL_W["frontend"](
            torch.from_numpy(np.asarray(wav, dtype=np.float32))
            .unsqueeze(0)).numpy()[0]
        return w, car_baseline._resample_mel(mel, 40).astype(np.float32)
    except Exception as exc:  # noqa: BLE001 - report, never crash pool
        log(f"zh tpl: failed on {w!r}: {exc}")
        return w, None


def stage_templates(args: argparse.Namespace) -> int:
    """Verify EN template coverage; build the zh WS7 single-voice cache.

    EN: the base (core+distractors) + WS2 ext (rare_extra) caches already
    cover 100% of the WS7 words with the SAME 4-voice protocol -- the
    stage verifies coverage and writes a report (no build).

    zh: the v2 4-voice cache covers only the base pool; the WS7
    distractor words are rendered with ONE consistent piper voice
    (zh_CN-huayan-medium) into ``car_templates_ws7_zh.npz`` (targets +
    distractors alike -- internally consistent within the condition).

    Args:
        args: Parsed CLI args (lang, workers, force).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    cfg = _lang_cfg(lang)
    records, _meta = ws7c.load_ws7(lang)
    words = sorted(
        {str(r["target"]) for r in records}
        | {d["word"] for r in records for d in r["distractors"]}
    )
    if lang == "en":
        import car_baseline

        vocab_e = common.read_json(cfg["vocab_path"])
        frontend = scoring.make_frontend()
        base = car_baseline.build_templates_seq(
            sorted(set(vocab_e["core"]) | set(vocab_e["distractors"])),
            voices=["piper:en_US-lessac-high", "piper:en_US-ryan-medium",
                    "piper:en_US-amy-medium", "piper:en_US-danny-low"],
            frontend=frontend,
            cache_path=DATA_DIR / "car_templates_e2e_seq.npz",
        )
        ext_path = DATA_DIR / "car_templates_e2e_seq_ext.npz"
        ext: dict = {}
        if ext_path.exists():
            blob = np.load(ext_path, allow_pickle=True)
            ext = {str(w): blob[f"seq_{i}"]
                   for i, w in enumerate(blob["words"])}
        have = {w for w in words if w in base or w in ext}
        report = {
            "lang": "en", "n_words": len(words), "n_covered": len(have),
            "coverage": round(len(have) / len(words), 4),
            "missing": sorted(set(words) - have)[:50],
            "provenance": "base 4-voice cache + WS2 ext 4-voice cache "
                          "(same protocol; 100% coverage expected)",
        }
        _results_dir(lang).mkdir(parents=True, exist_ok=True)
        save_json(_results_dir(lang) / "ws7_template_coverage.json", report)
        log(f"EN templates: coverage {len(have)}/{len(words)}")
        if len(have) < len(words):
            raise RuntimeError(f"EN WS7 template coverage incomplete: "
                               f"{len(words) - len(have)} missing")
        return 0
    # zh: build the single-voice WS7 template cache (resumable)
    tpl_path = cfg["tpl_cache"]
    existing: dict = {}
    if tpl_path.exists() and not args.force:
        blob = np.load(tpl_path, allow_pickle=True)
        existing = {str(w): blob[f"seq_{i}"]
                    for i, w in enumerate(blob["words"])}
        if set(words) <= set(existing):
            log(f"zh WS7 templates: cache complete ({len(existing)}); no-op")
            return 0
    todo = [w for w in words if w not in existing]
    log(f"zh WS7 templates: building {len(todo)}/{len(words)} words "
        f"(piper zh_CN-huayan-medium, workers={args.workers})...")
    from multiprocessing import Pool

    done = dict(existing)
    failures: list = []
    with Pool(processes=args.workers, initializer=_tpl_init) as pool:
        for i, (w, tpl) in enumerate(
                pool.imap_unordered(_tpl_one, todo, chunksize=16), 1):
            if tpl is None:
                failures.append(w)
                continue
            done[w] = tpl
            if i % 500 == 0:
                log(f"zh tpl: {i}/{len(todo)} done ({len(done)} cached)")
    ordered = [w for w in words if w in done]
    tpl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tpl_path.with_suffix(".tmp.npz")
    np.savez(tmp, words=np.asarray(ordered),
             **{f"seq_{i}": done[w] for i, w in enumerate(ordered)})
    tmp.replace(tpl_path)
    save_json(_results_dir(lang) / "ws7_template_coverage.json", {
        "lang": "zh", "n_words": len(words), "n_built": len(ordered),
        "coverage": round(len(ordered) / len(words), 4),
        "n_failed": len(failures), "failed_sample": failures[:50],
        "provenance": "single-voice piper zh_CN-huayan-medium (all WS7 "
                      "words: targets + distractors; consistent within "
                      "the condition; edge-tts not scalable to 13k words)",
    })
    log(f"zh WS7 templates: saved {len(ordered)}/{len(words)} "
        f"(failed {len(failures)}) -> {tpl_path}")
    return 0


# ---------------------------------------------------------------------------
# stage: build (S3 condition sets)
# ---------------------------------------------------------------------------

def stage_build(args: argparse.Namespace) -> int:
    """Build + cache the per-seed WS7 condition sets (CPU-only).

    Args:
        args: Parsed CLI args (lang, seeds, no_cache).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    ctx = build_ctx_ws7(args, need_model=False, need_asr=False,
                        need_templates=False)
    for seed in args.seeds:
        get_condition(lang, seed, ctx, no_cache=args.no_cache)
    return 0


# ---------------------------------------------------------------------------
# stage: calscore + calibrate (S4 recalibration)
# ---------------------------------------------------------------------------

def _cal_cache_name(lang: str, args: argparse.Namespace) -> str:
    suffix = f"_lim{args.limit_cal}" if args.limit_cal else ""
    return f"cal_scores_ws7{suffix}.json"


def stage_calscore(args: argparse.Namespace) -> int:
    """Score the WS7 homophone calibration split (disc + CAR).

    Args:
        args: Parsed CLI args (lang, limit_cal, no_cache).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    ctx = build_ctx_ws7(args)
    path = _cache_path(lang, _cal_cache_name(lang, args))
    if path.exists() and not args.no_cache:
        log(f"{lang} cal: cache hit {path.name}")
        return 0
    idx, cand, labels = ws7c.build_ws7_cal_lists(ctx["cal_items"],
                                                 ctx["ws7_map"])
    if args.limit_cal:
        # class-balanced slice (pivot_cal is present-first; the gate fit
        # needs both classes even in smoke mode)
        pres = [i for i, l in zip(idx, labels) if l == 1][: args.limit_cal // 2]
        abs_ = [i for i, l in zip(idx, labels) if l == 0][: args.limit_cal // 2]
        keep = sorted(set(pres) | set(abs_))
        pos_in_idx = {it: k for k, it in enumerate(idx)}
        idx = keep
        cand = [cand[pos_in_idx[i]] for i in keep]
        labels = [labels[pos_in_idx[i]] for i in keep]
    waves = [ctx["cal_waves"][i] for i in idx]
    classes = [str(ctx["cal_items"][i].get("class")) for i in idx]
    log(f"{lang} cal: scoring {len(cand)} items x "
        f"~{np.mean([len(c) for c in cand]):.1f} cands...")
    nm_cal = make_nm_map(ctx["vocab"], [[it["word"]] for it in ctx["cal_items"]])
    disc, car = _score_lang(rpe, ctx, waves, cand, nm_cal, 901)
    blob = {
        "lang": lang, "cal_seed": ws7c.CAL_SEED,
        "cand_words": cand, "classes": classes, "labels": labels,
        "disc": [x.tolist() for x in disc],
        "car": [x.tolist() for x in car],
        "k_dist": sorted(Counter(len(c) - 1 for c in cand).items()),
    }
    save_json(path, blob)
    log(f"{lang} cal: cached -> {path.name}")
    return 0


def _load_gates(args: argparse.Namespace, ctx: dict) -> tuple:
    """Load the cal blob (or score fresh) -> (gates, thresholds)."""
    lang = args.lang
    path = _cache_path(lang, _cal_cache_name(lang, args))
    blob = load_json(path) if path.exists() else get_cal_blob(lang, ctx)
    gates = fit_ws7_gates(blob, tuple(args.target_fprs))
    thr = resolve_thresholds(gates, DEPLOY_FPR)
    return gates, thr


def stage_calibrate(args: argparse.Namespace) -> int:
    """Fit the WS7 gate calibrations + write the calibration report.

    Args:
        args: Parsed CLI args (lang, target_fprs, limit_cal).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    ctx = build_ctx_ws7(args, need_model=False, need_asr=False)
    gates, thr = _load_gates(args, ctx)
    summary = {k: v for k, v in gates.items() if k != "_fit"}
    summary["meta"]["deploy_fpr"] = DEPLOY_FPR
    summary["meta"]["deploy_thresholds"] = {
        "car_word": thr["car_word"], "car_utt": thr["car_utt"],
        "jepa_utt": thr["jepa_utt"],
    }
    save_json(_results_dir(lang) / f"ws7_calibration__{args.tag}.json", summary)
    log(f"{lang}: WS7 calibration written "
        f"(car_word thr={thr['car_word']:.4f}, car_utt={thr['car_utt']:.4f}, "
        f"jepa_utt={thr['jepa_utt']:.4f})")
    return 0


# ---------------------------------------------------------------------------
# stage: score (e2e gate scores per seed)
# ---------------------------------------------------------------------------

def _lim_suffix(args: argparse.Namespace) -> str:
    return f"_lim{args.limit_items}" if args.limit_items else ""


def stage_score(args: argparse.Namespace) -> int:
    """Compute (or reuse) WS7 e2e gate scores for the given seeds.

    Args:
        args: Parsed CLI args (lang, seeds, limit_items, no_cache).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    ctx = build_ctx_ws7(args, need_model=True, need_asr=False)
    for seed in args.seeds:
        cond = get_condition(lang, seed, ctx)
        get_e2e_scores_ws7(lang, seed, "pos", cond, ctx, args.no_cache)
        get_e2e_scores_ws7(lang, seed, "anti", cond, ctx, args.no_cache)
    return 0


# ---------------------------------------------------------------------------
# stage: e2e (S5 runs -- 6 arms x seeds, decode + evaluate + tier metrics)
# ---------------------------------------------------------------------------

def _first_pass_ws7(asr, lang: str, waves: list, cache_key: str) -> list:
    """Unbiased first-pass hypotheses (lang-aware), disk-cached.

    Args:
        asr: WhisperASR instance.
        lang: ``en`` or ``zh``.
        waves: Utterance waveforms.
        cache_key: Cache file stem (under the lang cache dir).

    Returns:
        List of hypothesis token lists.
    """
    import zh_lang

    path = _cache_path(lang, f"hyps_{cache_key}.json")
    if path.exists():
        return load_json(path)
    if lang == "en":
        hyps, _ = asr.transcribe(waves, batch_size=8)
    else:
        hyps, _ = asr.transcribe(waves, batch_size=8, language="zh",
                                 tokenize_fn=zh_lang.tokenize_zh)
    save_json(path, hyps)
    log(f"{lang} first-pass cached: {path.name} ({len(hyps)} utts)")
    return hyps


def _decode_ws7(asr, lang: str, waves: list, lists: list, alpha: float,
                cache_key: str) -> list:
    """Biased decode pass (lang-aware fusion kwargs), disk-cached.

    Args:
        asr: WhisperASR instance.
        lang: ``en`` or ``zh``.
        waves: Utterance waveforms.
        lists: Per-item injected word lists.
        alpha: Fusion bias magnitude.
        cache_key: Cache file stem.

    Returns:
        List of hypothesis token lists.
    """
    import zh_lang

    path = _cache_path(lang, f"hyps_{cache_key}.json")
    if path.exists():
        return load_json(path)
    if lang == "en":
        h, _ = asr.transcribe(waves, lists, alpha_gate=alpha, batch_size=8)
    else:
        h, _ = asr.transcribe(waves, lists, alpha_gate=alpha, batch_size=8,
                              language="zh", tokenize_fn=zh_lang.tokenize_zh,
                              bare_only=True)
    save_json(path, h)
    return h


def _truncate_cond(cond: dict, n: int) -> dict:
    """Truncate a condition to its first n pos + n anti items (smoke)."""
    out = dict(cond)
    for key in ("pos_items", "pos_wave_idx", "bias_pos", "tiers_pos",
                "anti_items", "anti_wave_idx", "bias_anti", "tiers_anti"):
        out[key] = cond[key][:n]
    return out


def run_seed_e2e(lang: str, seed: int, ctx: dict, thr: dict, gates: dict,
                 alpha: float, args: argparse.Namespace) -> dict:
    """Run every WS7 arm for one seed and evaluate (standard + tier).

    Args:
        lang: ``en`` or ``zh``.
        seed: Run seed.
        ctx: Shared context.
        thr: Deployment thresholds (resolve_thresholds).
        gates: Fitted gates (for the word-gate probability readout).
        alpha: Fusion bias magnitude.
        args: Parsed CLI args (limit_items, no_cache).

    Returns:
        Per-seed results dict (meta / condition_stats / separability /
        gate_probs_anti / thresholds / arms).
    """
    import run_v2_zh

    asr = ctx["asr"]
    cond = get_condition(lang, seed, ctx)
    if args.limit_items:
        cond = _truncate_cond(cond, args.limit_items)
    lim = _lim_suffix(args)
    pos_idx, anti_idx = cond["pos_wave_idx"], cond["anti_wave_idx"]
    pos_waves = [ctx["pos_waves"][i] for i in pos_idx]
    anti_waves = [ctx["anti_waves"][i] for i in anti_idx]
    pos_items = cond["pos_items"]
    anti_items = cond["anti_items"]
    pos_refs = [ctx["pos_refs"][i] for i in pos_idx]
    pos_spans = [ctx["pos_spans"][i] for i in pos_idx]
    anti_refs = [ctx["anti_refs"][j] for j in anti_idx]
    bias_pos, bias_anti = cond["bias_pos"], cond["bias_anti"]
    tiers_pos, tiers_anti = cond["tiers_pos"], cond["tiers_anti"]

    if args.limit_items:
        # smoke path: score the truncated lists fresh (the (seed, set)
        # score cache may hold untruncated scores)
        nm_map = ws7_nm_map(ctx["vocab"], bias_pos, bias_anti)
        disc_pos, car_pos = _score_lang(rpe, ctx, pos_waves, bias_pos,
                                        nm_map, seed + 31)
        disc_anti, car_anti = _score_lang(rpe, ctx, anti_waves, bias_anti,
                                          nm_map, seed + 31)
    else:
        disc_pos, car_pos = get_e2e_scores_ws7(lang, seed, "pos", cond, ctx,
                                               args.no_cache)
        disc_anti, car_anti = get_e2e_scores_ws7(lang, seed, "anti", cond,
                                                 ctx, args.no_cache)

    hyps_pos0 = _first_pass_ws7(asr, lang, pos_waves, f"b0_pos_s{seed}{lim}")
    hyps_anti0 = _first_pass_ws7(asr, lang, anti_waves, f"b0_anti_s{seed}{lim}")

    blocks: dict = {}
    for arm in ARMS:
        if arm == "no_gate":
            inj_pos, inj_anti = None, None
            hyps_pos, hyps_anti = hyps_pos0, hyps_anti0
        elif arm == "always_boost":
            inj_pos = [list(bl) for bl in bias_pos]
            inj_anti = [list(bl) for bl in bias_anti]
        else:
            inj_pos = ws7_injection_lists(arm, disc_pos, car_pos, bias_pos, thr)
            inj_anti = ws7_injection_lists(arm, disc_anti, car_anti,
                                           bias_anti, thr)
        if arm != "no_gate":
            hyps_pos = (hyps_pos0 if not any(inj_pos) else
                        _decode_ws7(asr, lang, pos_waves, inj_pos, alpha,
                                    f"{arm}_s{seed}_pos_a{alpha}{lim}"))
            hyps_anti = (hyps_anti0 if not any(inj_anti) else
                         _decode_ws7(asr, lang, anti_waves, inj_anti, alpha,
                                     f"{arm}_s{seed}_anti_a{alpha}{lim}"))
        gate_pos = inj_pos if arm in GATED_ARMS else None
        gate_anti = inj_anti if arm in GATED_ARMS else None
        if lang == "en":
            block = rpe.evaluate_block(
                arm, pos_refs, hyps_pos, pos_items, bias_pos, gate_pos,
                anti_refs, hyps_anti, anti_items, bias_anti, gate_anti,
            )
        else:
            block = run_v2_zh.evaluate_block_zh(
                arm, pos_refs, pos_spans, hyps_pos, pos_items, bias_pos,
                gate_pos, anti_refs, hyps_anti, anti_items, bias_anti,
                gate_anti,
            )
        block["ws7_decode_fa"] = ws7_tier_decode_fa(
            lang, hyps_anti, anti_refs, bias_anti, tiers_anti)
        if arm in GATED_ARMS or arm == "always_boost":
            inj_for_fa = (inj_anti if arm in GATED_ARMS
                          else [list(bl) for bl in bias_anti])
            block["ws7_inject_fa"] = ws7_tier_inject_fa(
                inj_for_fa, bias_anti, tiers_anti)
        blocks[arm] = block
        log(f"{lang} s{seed} {arm}: recall={block['hotword_recall']} "
            f"anti_fa={block['anti_false_accept']} "
            f"fa_target={block['ws7_decode_fa']['fa_item_target']}")

    # arm-independent score-level diagnostics (per seed)
    sep = ws7_pos_separability(disc_pos, car_pos, bias_pos, tiers_pos,
                               n_perm=100, rng_seed=seed)
    gate_probs = ws7_gate_probs_anti(
        disc_anti, bias_anti, tiers_anti, gates["_fit"]["jepa_word_gate"])
    return {
        "meta": {"lang": lang, "seed": seed, "arms": list(ARMS),
                 "deploy_fpr": DEPLOY_FPR, "alpha_gate": alpha,
                 "model": "whisper-large-v3 (frozen)",
                 "checkpoint": ctx["ckpt_dir"], "gpu": ctx["gpu_name"],
                 "limit_items": args.limit_items},
        "condition_stats": cond["stats"],
        "separability": sep,
        "gate_probs_anti": gate_probs,
        "thresholds": {"car_word": thr["car_word"], "car_utt": thr["car_utt"],
                       "jepa_utt": thr["jepa_utt"]},
        "arms": blocks,
    }


def stage_e2e(args: argparse.Namespace) -> int:
    """Run the WS7 decode+evaluation for each seed (all arms).

    Args:
        args: Parsed CLI args (lang, seeds, limit_items, alpha_gate).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    ctx = build_ctx_ws7(args)
    alpha = args.alpha_gate or ALPHA_GATE_DEFAULT
    gates, thr = _load_gates(args, ctx)
    for seed in args.seeds:
        out_path = _results_dir(lang) / f"ws7_results_s{seed}__{args.tag}.json"
        if out_path.exists() and not args.no_cache:
            log(f"{lang} s{seed}: results exist -> {out_path.name} (skip; "
                f"--no-cache to rerun)")
            continue
        res = run_seed_e2e(lang, seed, ctx, thr, gates, alpha, args)
        save_json(out_path, res)
        log(f"{lang} s{seed}: saved -> {out_path.name}")
    return 0


# ---------------------------------------------------------------------------
# stage: metrics (S6 aggregation)
# ---------------------------------------------------------------------------

def _load_seed_results(lang: str, args: argparse.Namespace) -> dict:
    """Load all per-seed WS7 results for one language."""
    out: dict = {}
    for seed in args.seeds:
        path = _results_dir(lang) / f"ws7_results_s{seed}__{args.tag}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing WS7 results: {path}")
        out[str(seed)] = load_json(path)
    return out


def _ws7_arm_extras(block: dict) -> dict:
    """Flatten an arm block's WS7 extras into tidy-friendly scalars."""
    dfa = block.get("ws7_decode_fa", {})
    ifa = block.get("ws7_inject_fa", {})
    flat: dict = {}
    for k in ("fa_item_any", "fa_item_target", "fa_cand_target"):
        if k in dfa:
            flat[k] = dfa[k]
    for t, v in dfa.get("fa_item_by_tier", {}).items():
        flat[f"fa_item_{t}"] = v
    for t, v in dfa.get("fa_cand_by_tier", {}).items():
        flat[f"fa_cand_{t}"] = v
    for k in ("inject_rate_anti", "inject_target"):
        if k in ifa:
            flat[k] = ifa[k]
    for t, v in ifa.get("inject_by_tier", {}).items():
        flat[f"inject_{t}"] = v
    return flat


def stage_metrics(args: argparse.Namespace) -> int:
    """Aggregate the per-seed WS7 results into metrics tables (S6).

    Writes ``ws7_metrics__{tag}.json`` (seed x arm nested + cross-seed
    mean/std) and ``ws7_metrics__{tag}_tidy.csv`` (arm, metric, value).

    Args:
        args: Parsed CLI args (lang, seeds, tag).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    seed_res = _load_seed_results(lang, args)
    seeds = sorted(seed_res)
    agg: dict = {"meta": {"lang": lang, "seeds": seeds,
                          "deploy_fpr": DEPLOY_FPR,
                          "tier_order": list(TIER_ORDER[lang])},
                 "arms": {}, "seed_level": {}}
    for arm in ARMS:
        per_seed = [seed_res[s]["arms"][arm] for s in seeds]
        entry: dict = {"n_seeds": len(per_seed)}
        keys = set()
        for b in per_seed:
            keys |= {k for k, v in b.items()
                     if not isinstance(v, (dict, list)) and k != "method"}
            keys |= set(_ws7_arm_extras(b))
        for k in sorted(keys):
            vals = []
            for b in per_seed:
                v = b.get(k)
                if v is None:
                    v = _ws7_arm_extras(b).get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals.append(float(v))
            if vals:
                entry[k] = {"mean": round(float(np.mean(vals)), 4),
                            "std": round(float(np.std(vals)), 4),
                            "per_seed": vals}
        agg["arms"][arm] = entry
    for s in seeds:
        r = seed_res[s]
        sep = r.get("separability", {})
        agg["seed_level"][s] = {
            "condition_stats": r.get("condition_stats"),
            "best_f1_disc": sep.get("best_f1_disc"),
            "best_f1_car": sep.get("best_f1_car"),
            "recall_h_disc": sep.get("recall_h_disc"),
            "recall_h_car": sep.get("recall_h_car"),
            "best_f1_disc_by_tier": sep.get("best_f1_disc_by_tier"),
            "best_f1_car_by_tier": sep.get("best_f1_car_by_tier"),
            "recall_h_disc_by_tier": sep.get("recall_h_disc_by_tier"),
            "recall_h_car_by_tier": sep.get("recall_h_car_by_tier"),
            "best_f1_null": sep.get("best_f1_null"),
            "best_f1_null_sd": sep.get("best_f1_null_sd"),
            "gate_probs_anti": r.get("gate_probs_anti"),
            "thresholds": r.get("thresholds"),
        }
    save_json(_results_dir(lang) / f"ws7_metrics__{args.tag}.json", agg)
    rows = []
    for arm in ARMS:
        for k, v in agg["arms"][arm].items():
            if k == "n_seeds":
                continue
            for ps in v.get("per_seed", []):
                rows.append((arm, k, ps))
            rows.append((arm, k + "__mean", v["mean"]))
    path = _results_dir(lang) / f"ws7_metrics__{args.tag}_tidy.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "metric", "value"])
        for r in rows:
            w.writerow(r)
    log(f"{lang}: WS7 metrics written -> ws7_metrics__{args.tag}.json/csv")
    return 0


# ---------------------------------------------------------------------------
# stage: analyze (S7 figures + markdown + verdict)
# ---------------------------------------------------------------------------

def _mean_over_seeds(seed_res: dict, path: list):
    """Mean of a nested scalar path over seeds (None when unavailable)."""
    vals = []
    for s, r in seed_res.items():
        cur = r
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                cur = None
                break
            cur = cur[k]
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            vals.append(float(cur))
    return round(float(np.mean(vals)), 4) if vals else None


def stage_analyze(args: argparse.Namespace) -> int:
    """Merge seeds, render figures + markdown summary + verdict (S7).

    Args:
        args: Parsed CLI args (lang, seeds, tag).

    Returns:
        Exit code (0 ok).
    """
    lang = args.lang
    seed_res = _load_seed_results(lang, args)
    seeds = sorted(seed_res)
    rdir = _results_dir(lang)
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cal_path = rdir / f"ws7_calibration__{args.tag}.json"
    cal = load_json(cal_path) if cal_path.exists() else None

    md = _ws7_markdown(lang, seed_res, cal, seeds)
    (rdir / f"ws7_summary__{args.tag}.md").write_text(md, encoding="utf-8")
    log(f"{lang}: WS7 summary -> ws7_summary__{args.tag}.md")
    try:
        _ws7_figures(lang, seed_res, cal, seeds, fig_dir, args.tag)
    except ImportError:
        log("matplotlib unavailable -- skipping figures")
    print(md)
    return 0


def _ws7_markdown(lang: str, seed_res: dict, cal: dict | None,
                  seeds: list) -> str:
    """Render the WS7 markdown summary (tables + falsifiable verdict)."""
    tier_keys = TIER_ORDER[lang][1:]
    lines = [f"# WS7 homophone-stress results -- {lang.upper()}", ""]
    lines.append("- Protocol: v2.0 core (6 arms, seeds "
                 + ", ".join(seeds) + f", deploy FPR {DEPLOY_FPR}, "
                 f"alpha_gate {ALPHA_GATE_DEFAULT}); bias lists = tiered "
                 "homophone distractors (<=20/target, 1:1 balanced, "
                 "substring-filtered).")
    lines.append("- Framing: precision/false-accept BOUNDARY "
                 "characterization under phonetic-identity stress -- NOT "
                 "a recall-improvement claim (plan section 0/3).")
    lines.append("")
    cs = seed_res[seeds[0]].get("condition_stats", {})
    lines += [f"## Condition ({lang})", "",
              f"- e2e-block words: {cs.get('n_e2e_words')} | eligible "
              f"(>=1 distractor): {cs.get('n_eligible_words_pre_deal')} | "
              f"targets used: {cs.get('n_targets')}"
              f" (reused backgrounds: {cs.get('n_reused_backgrounds')}, "
              f"dropped w/o clean bg: "
              f"{cs.get('n_targets_dropped_no_clean_bg')})",
              f"- items: pos={cs.get('n_pos')} anti={cs.get('n_anti')} "
              f"(1:1 balance per target: {cs.get('balance_1to1')})",
              f"- mean distractors/target (anti side): {cs.get('mean_k')}",
              f"- leak check: {cs.get('leak_check')} | bg-pool check: "
              f"{cs.get('bg_pool_check')}", ""]
    std_keys = ("hotword_recall", "anti_false_accept", "gate_tpr_true",
                "gate_fpr_cand_anti", "gate_any_fa_anti")
    std_keys += ("overall_cer",) if lang == "zh" else ("overall_wer",)
    lines += ["## Arms (mean over seeds)", "",
              "| arm | " + " | ".join(std_keys) + " |",
              "|---|" + "---|" * len(std_keys)]
    for arm in ARMS:
        cells = []
        for k in std_keys:
            v = _mean_over_seeds(seed_res, ["arms", arm, k])
            cells.append(f"{v:.4f}" if v is not None else "--")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["## Tiered false-accept (decode level, anti set; item-level "
              "rate = fraction of anti items with a tier word falsely "
              "accepted)", "",
              "| arm | target | " + " | ".join(tier_keys) + " | any |",
              "|---|---|" + "---|" * (len(tier_keys) + 1)]
    for arm in ARMS:
        cells = [_mean_over_seeds(seed_res, ["arms", arm, "ws7_decode_fa",
                                             "fa_item_target"])]
        for t in tier_keys:
            cells.append(_mean_over_seeds(seed_res, ["arms", arm,
                                                     "ws7_decode_fa",
                                                     "fa_item_by_tier", t]))
        cells.append(_mean_over_seeds(seed_res, ["arms", arm,
                                                 "ws7_decode_fa",
                                                 "fa_item_any"]))
        lines.append(f"| {arm} | " + " | ".join(
            f"{v:.4f}" if isinstance(v, float) else "--" for v in cells)
            + " |")
    lines.append("")
    lines += ["## Tiered false-accept (candidate level: FA candidates / "
              "total tier candidates, anti set)", "",
              "| arm | " + " | ".join(tier_keys) + " |",
              "|---|" + "---|" * len(tier_keys)]
    for arm in ARMS:
        cells = []
        for t in tier_keys:
            v = _mean_over_seeds(seed_res, ["arms", arm, "ws7_decode_fa",
                                            "fa_cand_by_tier", t])
            cells.append(f"{v:.4f}" if v is not None else "--")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["## Injection-level tiered rates (gated + boost arms: "
              "injected / total tier candidates, anti set)", "",
              "| arm | inject_any | target | " + " | ".join(tier_keys) + " |",
              "|---|---|---|" + "---|" * len(tier_keys)]
    for arm in ARMS:
        if arm == "no_gate":
            continue
        row = [_mean_over_seeds(seed_res, ["arms", arm, "ws7_inject_fa",
                                           "inject_rate_anti"]),
               _mean_over_seeds(seed_res, ["arms", arm, "ws7_inject_fa",
                                           "inject_target"])]
        cells = [f"{v:.4f}" if isinstance(v, float) else "--" for v in row]
        for t in tier_keys:
            v = _mean_over_seeds(seed_res, ["arms", arm, "ws7_inject_fa",
                                            "inject_by_tier", t])
            cells.append(f"{v:.4f}" if v is not None else "--")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["## Separability (pos items: target vs homophone distractors)",
              "",
              "| metric | overall | " + " | ".join(
                  f"by {t}" for t in tier_keys) + " |",
              "|---|---|" + "---|" * len(tier_keys)]
    for label, key in (("Best-F1 disc", "best_f1_disc"),
                       ("Best-F1 CAR", "best_f1_car"),
                       ("Recall_H disc", "recall_h_disc"),
                       ("Recall_H CAR", "recall_h_car")):
        ov = _mean_over_seeds(seed_res, ["separability", key])
        byk = key + "_by_tier"
        cells = []
        for t in tier_keys:
            v = _mean_over_seeds(seed_res, ["separability", byk, t])
            cells.append(f"{v:.4f}" if v is not None else "--")
        lines.append(f"| {label} | {ov if ov is not None else '--'} | "
                     + " | ".join(cells) + " |")
    null = _mean_over_seeds(seed_res, ["separability", "best_f1_null"])
    null_sd = _mean_over_seeds(seed_res, ["separability", "best_f1_null_sd"])
    if null is not None:
        lines += ["", f"- permutation-null Best-F1 (chance level given the "
                      f"score configuration): {null}"
                      + (f" +/- {null_sd}" if null_sd else "")]
    # tier-matched chance references (pos side): k_t per item + exact
    # top-1 chance 1/(1+k_t) under score exchangeability. NOTE: Best-F1
    # has a high floor at small k_t (~0.67-0.75 at k_t=1 even when the
    # target loses) -- interpret tier Best-F1 against these refs.
    try:
        cond0 = load_json(COND_DIR / lang /
                          f"ws7_condition_s{seeds[0]}.json")
        refs = []
        for t in tier_keys:
            ks = [sum(1 for x in tr if x == t) for tr in cond0["tiers_pos"]]
            ks = [k for k in ks if k > 0]
            if ks:
                refs.append(f"{t}: k~{np.mean(ks):.1f}, chance top-1 "
                            f"{np.mean([1.0 / (1.0 + k) for k in ks]):.3f} "
                            f"({len(ks)} items)")
        if refs:
            lines.append("- tier chance refs (pos side): " + "; ".join(refs))
    except (FileNotFoundError, KeyError):
        pass
    lines.append("")
    gp = seed_res[seeds[0]].get("gate_probs_anti", {})
    if gp:
        lines += ["## Calibrated gate probabilities on anti items "
                  "(jepa_word calibrator applied to e2e disc scores)", "",
                  f"- mean P(present) overall: {gp.get('p_mean_all')} | "
                  f"target: {gp.get('p_mean_target')}",
                  "- mean P by tier: "
                  + json.dumps(gp.get("p_mean_by_tier", {}),
                               ensure_ascii=False), ""]
    if cal:
        lines += ["## Calibration on the WS7 homophone split", "",
                  "| gate | AUC | ECE(iso,CV5) | ECE(platt,CV5) | "
                  "FPR@95%TPR | recall@FPR1% |",
                  "|---|---|---|---|---|---|"]
        for gk in ("jepa_word", "car_word", "jepa_utt", "car_utt"):
            d = cal.get(gk, {})
            op = d.get("operating_points", {}).get("0.01", {})
            lines.append(f"| {gk} | {d.get('auc')} | {d.get('ece_iso_cv5')} "
                         f"| {d.get('ece_platt_cv5')} | "
                         f"{d.get('fpr_at_95tpr')} | {op.get('tpr')} |")
        thr = cal.get("meta", {}).get("deploy_thresholds", {})
        lines += ["", f"- deploy thresholds: {json.dumps(thr)}", ""]
    lines += _ws7_verdict(lang, seed_res, cal, seeds[0])
    return "\n".join(lines)


def _ws7_verdict(lang: str, seed_res: dict, cal: dict | None,
                 seeds0) -> list:
    """Render the falsifiable-criteria verdict (plan section 3).

    Args:
        lang: ``en`` or ``zh``.
        seed_res: Per-seed results.
        cal: Calibration summary (may be None).
        seeds0: First (reference) seed -- the condition file for tier n.

    Returns:
        List of markdown lines.
    """
    t1 = "T1" if lang == "zh" else "P0"
    lines = ["## Verdict vs falsifiable criteria (plan section 3)", ""]
    jepa_fa = [_mean_over_seeds(seed_res, ["arms", a, "anti_false_accept"])
               for a in ("jepa_utt_gate", "jepa_word_gate")]
    car_fa = [_mean_over_seeds(seed_res, ["arms", a, "anti_false_accept"])
              for a in ("car_utt_gate", "car_word_gate")]
    jepa_fa = [v for v in jepa_fa if v is not None]
    car_fa = [v for v in car_fa if v is not None]
    if jepa_fa and car_fa:
        je, ca = min(jepa_fa), max(car_fa)
        lines.append(f"- C1 (precision boundary): item-level anti FA -- "
                     f"JEPA best {je:.4f} vs CAR worst {ca:.4f} "
                     f"({'JEPA <= CAR' if je <= ca else 'JEPA > CAR'}); "
                     f"deploy operating point = FPR {DEPLOY_FPR}.")
        if max(jepa_fa + car_fa) == 0.0:
            lines.append("  - CAVEAT: decode-level FA is 0.0000 for EVERY "
                         "arm INCLUDING always_boost -- at alpha_gate 4.0 "
                         "the logits fusion never forces a bias word into "
                         "the transcription against clear background audio "
                         "(verified: zero bias-word occurrences in ANY anti "
                         "hypothesis). The decode-level criterion is "
                         "satisfied but NOT discriminating in this harness; "
                         "the binding precision evidence is the gate-level "
                         "injection rate at the 1% operating point + "
                         "calibration (ECE) + separability below.")
    if cal:
        for gk in ("jepa_word", "jepa_utt"):
            ece = cal.get(gk, {}).get("ece_iso_cv5")
            auc = cal.get(gk, {}).get("auc")
            ok = ece is not None and ece < 0.05
            lines.append(f"- C1 (calibrated probabilities): {gk} on the "
                         f"homophone split -- AUC {auc}, ECE(iso,CV5) {ece} "
                         f"({'< 0.05 OK' if ok else '>= 0.05'})")
    # per-tier candidate counts (anti side) from the condition, for n
    # awareness: EN P0 has ~8 candidates in the whole condition -> the
    # EN boundary statement must rest on the dominant tier (P1/P2), not
    # on P0 (the plan's honest-gap clause).
    tier_n: dict = {}
    try:
        cond_path = COND_DIR / lang / f"ws7_condition_s{seeds0}.json"
        cond = load_json(cond_path)
        tier_n = dict(Counter(t for tr in cond["tiers_anti"] for t in tr))
    except (FileNotFoundError, KeyError):
        pass
    null = _mean_over_seeds(seed_res, ["separability", "best_f1_null"])
    null_sd = _mean_over_seeds(seed_res, ["separability", "best_f1_null_sd"])
    # tier-matched chance references (pos side): k_t = distractors of the
    # tier per item; the exact top-1 chance under score exchangeability is
    # 1/(1+k_t). Best-F1 has a HIGH floor at small k_t (~0.67-0.75 at
    # k_t=1 even when the target loses), so the boundary verdict rests on
    # Recall_H (top-1 rate) vs its exact chance; Best-F1 is secondary.
    k_by_tier: dict = {}
    try:
        cond = load_json(COND_DIR / lang / f"ws7_condition_s{seeds0}.json")
        for t in TIER_ORDER[lang][1:]:
            ks = [sum(1 for x in tr if x == t) for tr in cond["tiers_pos"]]
            ks = [k for k in ks if k > 0]
            k_by_tier[t] = (
                round(float(np.mean(ks)), 2) if ks else None,
                round(float(np.mean([1.0 / (1.0 + k) for k in ks])), 4)
                if ks else None,
                len(ks),
            )
    except (FileNotFoundError, KeyError):
        pass
    min_n = 30  # tiers below this are reported but not verdict-bearing
    dominant = max((t for t in TIER_ORDER[lang][1:]
                    if tier_n.get(t, 0) >= min_n),
                   key=lambda t: tier_n.get(t, 0), default=None)
    near_chance_tiers = []
    for t in TIER_ORDER[lang][1:]:
        bf = _mean_over_seeds(seed_res, ["separability",
                                         "best_f1_disc_by_tier", t])
        bf_car = _mean_over_seeds(seed_res, ["separability",
                                             "best_f1_car_by_tier", t])
        rh = _mean_over_seeds(seed_res, ["separability",
                                         "recall_h_disc_by_tier", t])
        rh_car = _mean_over_seeds(seed_res, ["separability",
                                             "recall_h_car_by_tier", t])
        n = tier_n.get(t, 0)
        if bf is None:
            continue
        kbar, chance1, n_items = k_by_tier.get(t, (None, None, 0))
        small = "" if n >= min_n else f" [n={n} SMALL-SAMPLE -- not verdict-bearing]"
        chance_txt = (f"chance top-1 {chance1} (k~{kbar}, {n_items} items)"
                      if chance1 is not None else "")
        near = (rh is not None and chance1 is not None
                and n >= min_n and rh <= chance1 + 0.05)
        if near:
            near_chance_tiers.append(t)
        lines.append(f"- C2 at {t}{small}: Recall_H disc {rh} / CAR {rh_car} "
                     f"vs {chance_txt}"
                     + (" -- AT/NEAR CHANCE (gate cannot rank the target "
                        "above this tier)" if near else "")
                     + f"; Best-F1 disc {bf} / CAR {bf_car} vs overall "
                       f"null {null}"
                       + (f"+/-{null_sd}" if null_sd else "")
                       + (" (note: Best-F1 floor is high at small k_t)"
                          if kbar is not None and kbar <= 2 else ""))
    if dominant is not None:
        lines.append(f"- C2 summary: the verdict-bearing tier is "
                     f"{dominant} (dominant, n={tier_n.get(dominant)}); "
                     + ("acoustically-equivalent / near-identical "
                        "candidates sit AT/NEAR CHANCE for the acoustic-only "
                        "ranking signal -- the RC1-consistent boundary the "
                        "gate should KNOW about"
                        if near_chance_tiers else
                        "separability above chance at the dominant tier")
                     + ("" if lang == "zh" else
                        "; EN true homophones (P0, n=8) are too scarce to "
                        "bear a verdict -- the EN stress is a phoneme-ED<=2 "
                        "near-miss stress (honest gap, reported per tier)"))
    gp = seed_res[sorted(seed_res)[0]].get("gate_probs_anti", {})
    if gp:
        pbt = gp.get("p_mean_by_tier", {})
        lines.append("- C2 (gate output): mean P(present) on anti "
                     "distractors by tier = "
                     + json.dumps(pbt, ensure_ascii=False)
                     + f" (target {gp.get('p_mean_target')}) -- the "
                       "gate's calibrated belief on phonetically-similar "
                       "unspoken candidates")
    lines.append("- C3 (framing): recall numbers are descriptive -- this "
                 "experiment makes NO recall-improvement claim (random "
                 "backgrounds carry no disambiguating context).")
    lines.append("")
    return lines


def _ws7_figures(lang: str, seed_res: dict, cal: dict | None, seeds: list,
                 fig_dir: Path, tag: str) -> None:
    """Render the WS7 figures (tiered FA, separability, reliability, probs).

    Args:
        lang: ``en`` or ``zh``.
        seed_res: Per-seed results.
        cal: Calibration summary (may be None).
        seeds: Seed list (sorted strings).
        fig_dir: Destination directory.
        tag: Run tag (filename suffix).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tier_keys = TIER_ORDER[lang][1:]
    arm_colors = {
        "no_gate": "#999999", "always_boost": "#d62728",
        "car_word_gate": "#1f77b4", "car_utt_gate": "#aec7e8",
        "jepa_word_gate": "#2ca02c", "jepa_utt_gate": "#98df8a",
    }
    # Fig 1: two panels -- (a) decode-level item FA (alpha=4.0 fusion
    # ceiling: often 0 for every arm, annotated) and (b) injection-level
    # candidate rates by tier (the discriminating gate-level precision
    # evidence under homophone stress).
    cats = ["target"] + list(tier_keys)
    x = np.arange(len(cats))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 4.5))
    w = 0.8 / len(ARMS)
    for i, arm in enumerate(ARMS):
        ys = []
        for c in cats:
            if c == "target":
                v = _mean_over_seeds(seed_res, ["arms", arm, "ws7_decode_fa",
                                                "fa_item_target"])
            else:
                v = _mean_over_seeds(seed_res, ["arms", arm, "ws7_decode_fa",
                                                "fa_item_by_tier", c])
            ys.append(v if v is not None else 0.0)
        ax_a.bar(x + (i - len(ARMS) / 2 + 0.5) * w, ys, w, label=arm,
                 color=arm_colors.get(arm))
        ys2 = []
        for c in cats:
            if c == "target":
                v = _mean_over_seeds(seed_res, ["arms", arm, "ws7_inject_fa",
                                                "inject_target"])
            elif arm == "no_gate":
                v = None
            else:
                v = _mean_over_seeds(seed_res, ["arms", arm, "ws7_inject_fa",
                                                "inject_by_tier", c])
            ys2.append(v if v is not None else 0.0)
        ax_b.bar(x + (i - len(ARMS) / 2 + 0.5) * w, ys2, w, label=arm,
                 color=arm_colors.get(arm))
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats)
    ax_a.set_ylabel("item-level FA rate (anti set)")
    ax_a.set_title("(a) decode-level FA -- alpha=4.0 fusion ceiling "
                   "(0 for every arm incl. always_boost)", fontsize=9)
    ax_a.legend(fontsize=6)
    ax_a.grid(alpha=0.3, axis="y")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cats)
    ax_b.set_ylabel("injected / total tier candidates (anti set)")
    ax_b.set_title("(b) gate-level injection by tier (1% operating point)",
                   fontsize=9)
    ax_b.legend(fontsize=6)
    ax_b.grid(alpha=0.3, axis="y")
    fig.suptitle(f"WS7 tiered false-accept by arm -- {lang.upper()} "
                 "(mean over seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / f"ws7_tiered_fa_{lang}__{tag}.png", dpi=140)
    plt.close(fig)

    # Fig 2: separability (Best-F1 + Recall_H by tier) + null line
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in (
            (axes[0], "best_f1",
             "Best-F1 (target vs homophone distractors)"),
            (axes[1], "recall_h",
             "Recall_H analogue (target outranks all distractors)")):
        xs = np.arange(len(tier_keys))
        d_vals = [_mean_over_seeds(seed_res, ["separability",
                                              f"{key}_disc_by_tier", t])
                  for t in tier_keys]
        c_vals = [_mean_over_seeds(seed_res, ["separability",
                                              f"{key}_car_by_tier", t])
                  for t in tier_keys]
        ax.bar(xs - 0.2, [v or 0 for v in d_vals], 0.4, label="disc (JEPA)",
               color="#2ca02c")
        ax.bar(xs + 0.2, [v or 0 for v in c_vals], 0.4, label="CAR",
               color="#1f77b4")
        if key == "best_f1":
            null = _mean_over_seeds(seed_res, ["separability",
                                               "best_f1_null"])
            if null is not None:
                ax.axhline(null, color="k", ls="--", lw=1,
                           label=f"chance null {null}")
        ax.set_xticks(xs)
        ax.set_xticklabels(tier_keys)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("tier")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(fig_dir / f"ws7_separability_{lang}__{tag}.png", dpi=140)
    plt.close(fig)

    # Fig 3: reliability diagrams (calibration on the homophone split)
    if cal:
        panels = [k for k in ("jepa_word", "jepa_utt", "car_word", "car_utt")
                  if cal.get(k, {}).get("reliability")]
        if panels:
            fig_r, axes_r = plt.subplots(
                1, len(panels), figsize=(4.2 * len(panels), 4))
            axes_r = np.atleast_1d(axes_r)
            for ax, key in zip(axes_r, panels):
                d = cal[key]
                bins = d.get("reliability") or []
                ax.plot([0, 1], [0, 1], "k--", lw=1,
                        label="perfect calibration")
                if bins:
                    ax.plot([b["mean_p"] for b in bins],
                            [b["frac_pos"] for b in bins], "o-",
                            label=f"AUC {d.get('auc')}")
                ax.set_xlabel("mean predicted P(present)")
                ax.set_ylabel("empirical frequency")
                ax.set_title(f"{key} (WS7 homophone split)", fontsize=9)
                ax.legend(fontsize=7)
                ax.grid(alpha=0.3)
            fig_r.tight_layout()
            fig_r.savefig(fig_dir / f"ws7_reliability_{lang}__{tag}.png",
                          dpi=140)
            plt.close(fig_r)

    # Fig 4: gate P(present) by tier vs realized decode FA by tier
    gp = seed_res[seeds[0]].get("gate_probs_anti", {})
    p_by_tier = gp.get("p_mean_by_tier", {})
    if p_by_tier:
        fig_p, ax_p = plt.subplots(figsize=(7, 4))
        xs = np.arange(len(tier_keys))
        p_vals = [p_by_tier.get(t) or 0 for t in tier_keys]
        fa_vals = [_mean_over_seeds(seed_res, ["arms", "jepa_utt_gate",
                                               "ws7_inject_fa",
                                               "inject_by_tier", t]) or 0
                   for t in tier_keys]
        ax_p.bar(xs - 0.2, p_vals, 0.4, label="gate mean P(present)",
                 color="#2ca02c")
        ax_p.bar(xs + 0.2, fa_vals, 0.4,
                 label="gate-level injection rate (jepa_utt)",
                 color="#d62728")
        ax_p.set_xticks(xs)
        ax_p.set_xticklabels(tier_keys)
        ax_p.set_ylabel("rate / probability")
        ax_p.set_title(f"WS7 {lang.upper()}: calibrated gate probability vs "
                       "realized acceptance by tier (anti items)")
        ax_p.legend(fontsize=8)
        ax_p.grid(alpha=0.3, axis="y")
        fig_p.tight_layout()
        fig_p.savefig(fig_dir / f"ws7_gate_cal_tier_{lang}__{tag}.png",
                      dpi=140)
        plt.close(fig_p)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    """Parse args and dispatch the requested WS7 stage(s)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=["en", "zh"])
    parser.add_argument("--stage", default="all",
                        choices=["templates", "build", "calscore",
                                 "calibrate", "score", "e2e", "metrics",
                                 "analyze", "all"])
    parser.add_argument("--seeds",
                        default=",".join(str(s) for s in SEEDS_DEFAULT))
    parser.add_argument("--target-fprs", default="0.01,0.05")
    parser.add_argument("--alpha-gate", type=float, default=None,
                        help="fixed fusion bias (default: v2 pick 4.0)")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--tag", default="ws7")
    parser.add_argument("--limit-items", type=int, default=None,
                        help="truncate condition to N pos + N anti items "
                             "(smoke)")
    parser.add_argument("--limit-cal", type=int, default=None,
                        help="truncate the calibration split (smoke)")
    parser.add_argument("--workers", type=int, default=8,
                        help="template-build worker processes")
    parser.add_argument("--force", action="store_true",
                        help="rebuild caches that are already complete")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="smoke: 1 seed, 12 items, 40 cal items")
    args = parser.parse_args()

    args.seeds = [int(s) for s in args.seeds.split(",") if s]
    args.target_fprs = tuple(float(s) for s in args.target_fprs.split(",")
                             if s)
    if args.quick:
        args.seeds = args.seeds[:1]
        args.limit_items = args.limit_items or 12
        args.limit_cal = args.limit_cal or 40

    stages = {
        "templates": stage_templates, "build": stage_build,
        "calscore": stage_calscore, "calibrate": stage_calibrate,
        "score": stage_score, "e2e": stage_e2e, "metrics": stage_metrics,
        "analyze": stage_analyze,
    }
    if args.stage == "all":
        rc = 0
        chain = ("templates", "build", "calscore", "calibrate", "score",
                 "e2e", "metrics", "analyze")
        for name in chain:
            log(f"=== WS7 {args.lang} stage {name} ===")
            rc |= stages[name](args)
            if rc:
                break
        return rc
    return stages[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
