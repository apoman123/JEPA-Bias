"""Pivot E2E experiment: calibrated Mode A gate + LM/context disambiguation.

Implements the v1.7 pivot (docs/proposal.md, docs/PIVOT_E2E_PLAN.md): a
calibrated Mode-A acoustic-presence gate (discriminative head, present-vs-
absent) decides which bias words are injected into frozen Whisper, and an
LM/context disambiguation stage resolves borderline candidates using the
utterance's own first-pass transcript (phonetic confirmation).

PROTOCOL FIX (see pivot_protocol.py): the e2e_pos evaluation reference is
base-text + the spoken hotword at the audio-insertion position, so
b_tokens > 0 and B-WER / hotword-F1 become measurable. The anti-context
(U-side) measurement is unchanged.

Methods under ONE harness (same data, same bias lists, same calibration
discipline, same fusion path, same Whisper):

- ``b0_no_bias``      frozen Whisper, no biasing (base)
- ``b1_always_boost`` every bias word boosted (over-biasing negative control)
- ``b2_car_gate``     CAR heuristic gate at the same target-FPR operating point
- ``b3_modea_gate``   calibrated Mode-A disc-head gate, WORD level (pivot as
                      pre-registered; the word-level score saturates on
                      inserted-word audio -- reported honestly)
- ``b3u_modea_utt``   Mode-A gate at the UTTERANCE level (insertion detection:
                      inject all candidates iff the max disc score >= tau_utt)
- ``b4_gate_lm``      word-level gate + LM/context band-rule disambiguation
- ``b5_utt_lm``       utterance-level gate + LM/context word selection
                      (inject w iff insertion detected AND conf(w) >= theta)

Calibration splits use GATE-block words (disjoint from e2e words): the 4 s
gate set and an e2e-length calibration set built from test-clean utterances
whose seg_ids are excluded from the e2e sets (utterance-disjoint).

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/run_pivot_e2e.py --stage all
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
import scoring
from common import DATA_DIR, OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from jepa_bias.data.hotwords import distractor_sampling
from jepa_bias.eval.e2e_eval import (
    b_wer,
    edit_distance,
    hotword_recall_f1,
    occurrence_ker,
    u_wer,
    wer,
)
from jepa_bias.models.calibrator import IsotonicCalibrator, PlattCalibrator
from jepa_bias.training.train_verifier import VerifierConfig, load_checkpoint
from run_e2e import build_bias_lists, make_nm_map
from whisper_asr import WhisperASR, tokenize_words

PIVOT_DIR = OUT_DIR / "pivot_e2e"
CACHE_DIR = PIVOT_DIR / "cache"
ALPHA_GATE_GRID = (1.0, 2.0, 4.0, 8.0)  # same rescaled band as run_e2e (logit sigma ~1.5)
BAND_FPR = 0.25  # loose band-entry FPR for the LM disambiguation stage
THETA_GRID = tuple(round(0.40 + 0.05 * i, 2) for i in range(11))  # 0.40 .. 0.90
CAL_N_PRESENT = 400
CAL_N_ABSENT = 400
CAL_SEED = 20261224
HYBRID_N_DISTRACT = 20  # distractor candidates per calibration utterance (tuning)
SEEDS_DEFAULT = (20261221,)
N_SWEEP_DEFAULT = (0, 100)
METHODS = (
    "b0_no_bias", "b1_always_boost", "b2_car_gate", "b3_modea_gate",
    "b3u_modea_utt", "b4_gate_lm", "b5_utt_lm",
)


# ---------------------------------------------------------------------------
# small IO helpers
# ---------------------------------------------------------------------------

def _cache_path(name: str) -> Path:
    """Return the cache file path for a name (under CACHE_DIR).

    Args:
        name: Cache file stem.

    Returns:
        Path CACHE_DIR/<name>.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def load_json(path: Path) -> object:
    """Read a JSON file.

    Args:
        path: Source file.

    Returns:
        Parsed object.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: object) -> None:
    """Write JSON (indent=2), creating parents.

    Args:
        path: Destination file.
        obj: JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# calibration-set construction (e2e-length, gate words, utterance-disjoint)
# ---------------------------------------------------------------------------

def build_pivot_calibration_set(
    vocab: dict,
    e2e_pos_items: list[dict],
    e2e_anti_items: list[dict],
    n_present: int = CAL_N_PRESENT,
    n_absent: int = CAL_N_ABSENT,
    seed: int = CAL_SEED,
    name: str = "pivot_cal",
) -> tuple[list[np.ndarray], list[dict]]:
    """Build an e2e-length calibration set from utterances disjoint from e2e.

    Words come from the GATE block (disjoint from e2e words -- no train-on-
    test); backgrounds are test-clean utterances whose seg_ids are excluded
    from both e2e sets (utterance-disjoint). Insertion parameters match the
    e2e_pos construction (same SNR/speed/RIR ranges and voice mix, including
    the 20% cross-TTS hold-out slice).

    Args:
        vocab: Vocab dict (core words + blocks).
        e2e_pos_items: e2e_pos metas (for seg_id exclusion).
        e2e_anti_items: e2e_anti metas (for seg_id exclusion).
        n_present: Number of present (word inserted) items.
        n_absent: Number of absent (no insertion) items.
        seed: Builder seed.

    Returns:
        Tuple (waveforms, item metas with class present/absent).
    """
    from build_experiment_data import (
        PIPER_CACHE,
        PIPER_MODELS,
        VOICE_HOLDOUT,
        VOICES_TRAIN,
        _block_words,
        _load_npz,
        _save_npz,
    )
    from jepa_bias.data.insertion import InsertionPipeline
    from tts_backend import make_backend

    out_path = DATA_DIR / "inserted" / name
    if out_path.with_suffix(".npz").exists():
        log(f"{name}: exists, skip build")
        return _load_npz(out_path)

    test_waves, test_items = _load_npz(DATA_DIR / "segments" / "test")
    excluded = {it.get("seg_id") for it in e2e_pos_items + e2e_anti_items}
    pool = [
        i for i, it in enumerate(test_items)
        if it.get("id") not in excluded and test_waves[i].size >= int(1.5 * 16000)
    ]
    rng = np.random.default_rng(seed)
    gate_words = _block_words(vocab, "gate")
    nm_map = vocab["nm_map"]
    backends = {
        v: make_backend(v, PIPER_CACHE, PIPER_MODELS)
        for v in VOICES_TRAIN + [VOICE_HOLDOUT]
    }
    waves: list[np.ndarray] = []
    items: list[dict] = []
    for cls, n in (("present", n_present), ("absent", n_absent)):
        for i in range(n):
            seg_i = pool[int(rng.integers(0, len(pool)))]
            bg = test_waves[seg_i]
            word = gate_words[i % len(gate_words)]
            cross = bool(rng.uniform() < 0.2)
            voice = VOICE_HOLDOUT if cross else VOICES_TRAIN[i % len(VOICES_TRAIN)]
            pipeline = InsertionPipeline(
                sample_rate=16000,
                snr_db=(5.0, 25.0),
                speed_perturb_range=(0.9, 1.1),
                rir_prob=0.3,
                rng=np.random.default_rng(seed + 30000 + i),
            )
            if cls == "present":
                res = pipeline.insert_utterance(bg, word, None, backends[voice])
                pos = next(o for o in res.occurrences if o.kind == "pos")
                span = [pos.start_s, pos.end_s]
                audio = res.audio
            else:
                span = None
                audio = bg
            items.append({
                "class": cls, "seg_id": test_items[seg_i]["id"],
                "text": test_items[seg_i]["text"], "word": word,
                "nm_word": nm_map.get(word), "voice": voice,
                "cross_tts": cross, "pos_span_s": span,
            })
            waves.append(audio)
    _save_npz(out_path, waves, items)
    log(f"pivot_cal: built {len(waves)} items ({n_present} present / {n_absent} absent)")
    return waves, items


# ---------------------------------------------------------------------------
# scoring passes
# ---------------------------------------------------------------------------

def score_words_sliding(
    model,
    waves: list[np.ndarray],
    words_per_item: list[list[str]],
    nm_map: dict[str, str],
    frontend,
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    seed_base: int = 0,
    control_windows: int = 8,
    batch_size: int = 128,
    ms_per_phoneme: tuple | None = None,
    disc_space: str = "prob",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sliding-window disc-head + Mode-A scores for every candidate word.

    Args:
        model: VerifierModel with disc_head (eval mode).
        waves: Utterance waveforms.
        words_per_item: Per-utterance candidate word lists.
        nm_map: Word -> near-miss word (disc-head counterfactual input).
        frontend: Log-mel frontend.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function.
        seed_base: Base RNG seed (per-utterance seed = seed_base + i).
        control_windows: K control windows per item.
        batch_size: Scoring batch size.
        ms_per_phoneme: Window-duration prior; None = scoring default
            (EN phoneme scale). WS3 zh passes the Mandarin syllable range.
    disc_space: "logit" (default for the zh harness) returns the
        pre-saturation disc_logit max-pool; "prob" returns the legacy
        saturated disc_prob max-pool (kept for comparison). Falls back to
        disc_prob when the model emits no logits.

    Returns:
        Tuple (disc_scores, ra_scores): ragged lists of per-item np arrays
        (one entry per utterance, aligned with ``words_per_item``).
    """
    device = next(model.parameters()).device
    disc_out: list[np.ndarray] = []
    ra_out: list[np.ndarray] = []
    for i, (wav, words) in enumerate(zip(waves, words_per_item)):
        if not words:
            disc_out.append(np.zeros(0))
            ra_out.append(np.zeros(0))
            continue
        mel = frontend(
            torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
        ).to(device).squeeze(0)
        kwargs = {} if ms_per_phoneme is None else {"ms_per_phoneme": ms_per_phoneme}
        res = scoring.score_utterance_sliding(
            model, mel, words, nm_map, g2p_fn, phoneme_vocab, char_vocab,
            frontend, control_windows=control_windows, batch_size=batch_size,
            seed=seed_base + i, **kwargs,
        )
        disc = res["disc_max"]
        if disc_space == "logit" and res.get("disc_logit_max") is not None:
            disc = res["disc_logit_max"]
        disc_out.append(np.asarray(disc if disc is not None else res["r_a_max"]))
        ra_out.append(np.asarray(res["r_a_max"]))
    return disc_out, ra_out


def car_scores_sliding(
    waves: list[np.ndarray],
    words_per_item: list[list[str]],
    templates: dict[str, np.ndarray],
    frontend,
    g2p_fn,
    stride_frac: float = 0.5,
    frames_per_unit: int | None = None,
) -> list[np.ndarray]:
    """CAR coverage-similarity scores per candidate word (gate_b2 convention).

    Args:
        waves: Utterance waveforms.
        words_per_item: Per-utterance candidate word lists.
        templates: Word -> mel sequence templates.
        frontend: Log-mel frontend.
        g2p_fn: Grapheme-to-phoneme function (window length estimation).
        stride_frac: Window stride fraction.
        frames_per_unit: Mel frames per g2p unit for the candidate window;
            None = 7 (EN phoneme scale, ~70 ms). WS3 zh passes the Mandarin
            syllable scale (~26 frames at ~260 ms/syllable, calibrated from
            the rendered TTS pool).

    Returns:
        List of per-item score arrays (same shape as ``words_per_item``).
    """
    import car_baseline

    fpu = 7 if frames_per_unit is None else frames_per_unit
    out: list[np.ndarray] = []
    for wav, words in zip(waves, words_per_item):
        scores: list[float] = []
        mel = frontend(torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)).numpy()[0]
        t = mel.shape[1]
        for w in words:
            tmpl = templates.get(w)
            if tmpl is None:
                scores.append(0.0)
                continue
            n_ph = max(1, len(g2p_fn(w)))
            win = max(2, min(n_ph * fpu, t))
            spans = car_baseline.car_sliding_spans(t, win, stride_frac)
            span_scores = [
                car_baseline.car_score_coverage(mel[:, s:e], tmpl, center=True)
                for (s, e) in spans
            ]
            scores.append(max(span_scores) if span_scores else 0.0)
        out.append(np.asarray(scores))
    return out


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def fit_calibration(
    scores: np.ndarray,
    labels: np.ndarray,
    target_fprs: list[float],
) -> dict:
    """Fit isotonic + Platt calibrators and report operating points.

    ECE is computed with 5-fold cross-validation (in-sample isotonic ECE is
    optimistic); thresholds are picked in raw-score space at each target
    FPR (smallest feasible threshold = max TPR; the probability-space
    threshold is reported for interpretability via the fitted calibrator).

    Args:
        scores: Raw presence scores (calibration split).
        labels: 1 = present, 0 = absent-type negative.
        target_fprs: List of target FPRs to report operating points for.

    Returns:
        Dict with AUC, cross-validated ECE (isotonic/platt), fitted
        calibrators, and per-target-FPR threshold/tpr/fpr.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    l = np.asarray(labels, dtype=np.int64).ravel()
    rng = np.random.default_rng(0)
    order = rng.permutation(len(s))
    ece_iso_list, ece_platt_list = [], []
    n_folds = 5
    folds = np.array_split(order, n_folds)
    for f in range(n_folds):
        te = folds[f]
        tr = np.concatenate([folds[k] for k in range(n_folds) if k != f])
        if len(np.unique(l[tr])) < 2 or len(te) == 0:
            continue
        iso = IsotonicCalibrator().fit(s[tr], l[tr])
        platt = PlattCalibrator().fit(s[tr], l[tr])
        ece_iso_list.append(pp.compute_ece(iso.predict(s[te]), l[te]))
        ece_platt_list.append(pp.compute_ece(platt.predict(s[te]), l[te]))
    iso_full = IsotonicCalibrator().fit(s, l)
    platt_full = PlattCalibrator().fit(s, l)
    ops = {}
    for a in target_fprs:
        thr, tpr, fpr = pp.threshold_at_fpr(s, l, a)
        ops[str(a)] = {
            "threshold_raw": float(thr),
            "threshold_prob_iso": float(iso_full.predict(np.asarray([thr]))[0]),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
        }
    return {
        "n": int(len(s)),
        "n_pos": int((l == 1).sum()),
        "n_neg": int((l == 0).sum()),
        "auc": round(pp.auc_score(s, l), 4),
        "ece_iso_cv5": round(float(np.mean(ece_iso_list)), 4) if ece_iso_list else None,
        "ece_platt_cv5": round(float(np.mean(ece_platt_list)), 4) if ece_platt_list else None,
        "operating_points": ops,
        "calibrator_iso": iso_full,
        "calibrator_platt": platt_full,
    }


def calibrate_gates(
    model,
    gate_waves: list[np.ndarray],
    gate_items: list[dict],
    cal_waves: list[np.ndarray],
    cal_items: list[dict],
    nm_map: dict[str, str],
    templates: dict[str, np.ndarray],
    frontend,
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    target_fprs: list[float],
) -> dict:
    """Calibrate the Mode-A disc-head gate and the CAR gate on both splits.

    Scores are recomputed under the sliding-window inference distribution
    (max-pool shifts the score distribution vs oracle windows). The 4 s gate
    set contributes present-vs-absent pairs (near-miss items are reported as
    a diagnostic only -- they are acoustically ambiguous by construction and
    are NOT e2e-matched negatives); the e2e-length pivot_cal split is the
    primary operating point (matches e2e utterance length + background).

    Args:
        model: Trained VerifierModel with disc_head (eval mode).
        gate_waves: 4 s gate-set waveforms.
        gate_items: Gate-set metas (class present/absent/nearmiss).
        cal_waves: e2e-length calibration waveforms.
        cal_items: Calibration metas (class present/absent).
        nm_map: Word -> near-miss word.
        templates: CAR word templates.
        frontend: Log-mel frontend.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function.
        target_fprs: Target FPRs for operating points.

    Returns:
        Dict with keys ``full`` (calibrators + raw scores) and ``summary``
        (JSON-serializable calibration report).
    """
    cache = _cache_path(f"cal_scores_v1_n{len(cal_items)}.json")
    if cache.exists():
        blob = load_json(cache)
        log("calibration: loaded cached scores")
    else:
        gate_words = [[it["word"]] for it in gate_items]
        cal_words = [[it["word"]] for it in cal_items]
        log("calibration: sliding disc-head scoring on gate set...")
        g_disc, g_ra = score_words_sliding(
            model, gate_waves, gate_words, nm_map, frontend,
            phoneme_vocab, char_vocab, g2p_fn, seed_base=101,
        )
        log("calibration: sliding disc-head scoring on pivot_cal set...")
        c_disc, c_ra = score_words_sliding(
            model, cal_waves, cal_words, nm_map, frontend,
            phoneme_vocab, char_vocab, g2p_fn, seed_base=501,
        )
        log("calibration: CAR sliding scores on both splits...")
        g_car = car_scores_sliding(gate_waves, gate_words, templates, frontend, g2p_fn)
        c_car = car_scores_sliding(cal_waves, cal_words, templates, frontend, g2p_fn)
        blob = {
            "g_disc": [x.tolist() for x in g_disc],
            "g_ra": [x.tolist() for x in g_ra],
            "c_disc": [x.tolist() for x in c_disc],
            "c_ra": [x.tolist() for x in c_ra],
            "g_car": [x.tolist() for x in g_car],
            "c_car": [x.tolist() for x in c_car],
        }
        save_json(cache, blob)
        log(f"calibration: scores cached -> {cache.name}")

    gate_classes = [it["class"] for it in gate_items]
    cal_classes = [it["class"] for it in cal_items]
    mask_pa = [c in ("present", "absent") for c in gate_classes]
    g_s = np.asarray([blob["g_disc"][i][0] for i in range(len(gate_items)) if mask_pa[i]])
    g_l = np.asarray(
        [1 if gate_classes[i] == "present" else 0 for i in range(len(gate_items)) if mask_pa[i]]
    )
    c_s = np.asarray([blob["c_disc"][i][0] for i in range(len(cal_items))])
    c_l = np.asarray([1 if cal_classes[i] == "present" else 0 for i in range(len(cal_items))])
    g_car_s = np.asarray(
        [blob["g_car"][i][0] for i in range(len(gate_items)) if mask_pa[i]]
    )
    c_car_s = np.asarray([blob["c_car"][i][0] for i in range(len(cal_items))])

    cal = {
        "gate4s_present_vs_absent": fit_calibration(g_s, g_l, target_fprs),
        "pivot_cal_e2elen": fit_calibration(c_s, c_l, target_fprs),
    }
    cal["car_gate4s"] = {
        "auc": round(pp.auc_score(g_car_s, g_l), 4),
        "operating_points": {
            str(a): {"threshold": float(np.quantile(g_car_s[g_l == 0], 1.0 - a))}
            for a in target_fprs
        },
    }
    cal["car_pivot_cal"] = {
        "auc": round(pp.auc_score(c_car_s, c_l), 4),
        "operating_points": {
            str(a): {"threshold": float(np.quantile(c_car_s[c_l == 0], 1.0 - a))}
            for a in target_fprs
        },
    }
    nm_mask = [c == "nearmiss" for c in gate_classes]
    nm_s = np.asarray([blob["g_disc"][i][0] for i in range(len(gate_items)) if nm_mask[i]])
    cal["nearmiss_diag"] = {
        "n": int(sum(nm_mask)),
        "mean_disc_score": round(float(nm_s.mean()), 4) if len(nm_s) else None,
        "note": (
            "near-miss items are acoustically ambiguous (Mode B dead, RC1); "
            "excluded from calibration negatives"
        ),
    }

    def _summ(d: dict) -> dict:
        return {k: v for k, v in d.items() if k in (
            "n", "n_pos", "n_neg", "auc", "ece_iso_cv5", "ece_platt_cv5",
            "operating_points",
        )}

    summary = {
        "gate4s_present_vs_absent": _summ(cal["gate4s_present_vs_absent"]),
        "pivot_cal_e2elen": _summ(cal["pivot_cal_e2elen"]),
        "car_gate4s": cal["car_gate4s"],
        "car_pivot_cal": cal["car_pivot_cal"],
        "nearmiss_diag": cal["nearmiss_diag"],
    }
    return {"full": cal, "summary": summary}


# ---------------------------------------------------------------------------
# LM/context disambiguation (hybrid tuning)
# ---------------------------------------------------------------------------

def first_pass_hypotheses(
    asr: WhisperASR,
    waves: list[np.ndarray],
    cache_key: str,
    batch_size: int = 8,
) -> list[list[str]]:
    """Unbiased first-pass transcription with a disk cache.

    Args:
        asr: WhisperASR instance.
        waves: Utterance waveforms.
        cache_key: Cache file stem under CACHE_DIR.
        batch_size: Decoding batch size.

    Returns:
        List of hypothesis word lists.
    """
    path = _cache_path(f"hyps_{cache_key}.json")
    if path.exists():
        return load_json(path)
    hyps, _ = asr.transcribe(waves, batch_size=batch_size)
    save_json(path, hyps)
    log(f"first-pass cached: {path.name} ({len(hyps)} utterances)")
    return hyps


def tune_hybrid(
    model,
    cal_waves: list[np.ndarray],
    cal_items: list[dict],
    cal_hyps: list[list[str]],
    vocab: dict,
    nm_map: dict[str, str],
    frontend,
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    target_fprs: list[float],
    n_distract: int = HYBRID_N_DISTRACT,
    seed: int = 777,
) -> dict:
    """Tune the LM/context band-rule on the calibration split (gate words).

    Per calibration utterance the candidate set is [query word] + K seeded
    distractors (words occurring in the base transcript excluded). Each
    candidate gets the sliding-window disc-head score and the phonetic-
    confirmation score against the first-pass transcript. The band rule
    injects when ``p >= tau_hi`` (clear acoustic accept) or
    ``p >= tau_lo AND conf >= theta`` (borderline + linguistic corroboration).
    ``theta`` is chosen by candidate-level F1 on the calibration split
    (query word positive on present items, negative on absent items;
    distractors always negative).

    Args:
        model: Trained VerifierModel with disc_head (eval mode).
        cal_waves: pivot_cal waveforms.
        cal_items: pivot_cal metas.
        cal_hyps: First-pass hypotheses (unbiased) for the same waveforms.
        vocab: Vocab dict (distractor pool).
        nm_map: Word -> near-miss word.
        frontend: Log-mel frontend.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function.
        target_fprs: Target FPRs (tau_hi taken at each).
        n_distract: Distractor candidates per utterance.
        seed: Distractor sampling seed.

    Returns:
        Dict with per-alpha band parameters (theta curves included) plus the
        fitted candidate-level calibrator and raw candidate arrays.
    """
    cache = _cache_path(f"hybrid_cand_v1_n{n_distract}_s{seed}_cal{len(cal_items)}.json")
    rng = np.random.default_rng(seed)
    cand_words: list[list[str]] = []
    for it in cal_items:
        ref_words = set(tokenize_words(it.get("text", "")))
        word = it["word"]
        candidates = [
            w for w in vocab["distractors"]
            if w.lower() not in ref_words and w != word
        ]
        extra = distractor_sampling(
            candidates, n_distract, exclude={word}, seed=int(rng.integers(1 << 30))
        )
        cand_words.append([word] + extra)
    if cache.exists():
        blob = load_json(cache)
        log("hybrid tuning: loaded cached candidate scores")
    else:
        log(f"hybrid tuning: scoring {sum(len(w) for w in cand_words)} candidate slots...")
        disc, _ra = score_words_sliding(
            model, cal_waves, cand_words, nm_map, frontend,
            phoneme_vocab, char_vocab, g2p_fn, seed_base=901,
        )
        psim_cache: dict = {}
        conf = [
            np.asarray(
                [pp.first_pass_confirmation(cal_hyps[i], w, g2p_fn, psim_cache)
                 for w in cand_words[i]]
            )
            for i in range(len(cal_items))
        ]
        blob = {
            "cand_words": cand_words,
            "disc": [x.tolist() for x in disc],
            "conf": [x.tolist() for x in conf],
        }
        save_json(cache, blob)
        log(f"hybrid tuning: cached -> {cache.name}")

    # candidate-level labels: query word positive on present items, negative
    # on absent items; distractors always negative.
    labels: list[int] = []
    for i, it in enumerate(cal_items):
        q_label = 1 if it["class"] == "present" else 0
        labels.extend([q_label] + [0] * (len(cand_words[i]) - 1))
    s_all = np.asarray([v for row in blob["disc"] for v in row])
    l_all = np.asarray(labels)
    conf_flat = np.asarray([v for row in blob["conf"] for v in row])
    iso = IsotonicCalibrator().fit(s_all, l_all)

    out = {
        "n_candidates": int(len(s_all)),
        "auc_candidates": round(pp.auc_score(s_all, l_all), 4),
        "per_alpha": {},
    }
    n_neg_total = float((l_all == 0).sum())
    n_pos_total = float((l_all == 1).sum())
    # ---- utterance-level gate statistic (max over candidates per utterance) --
    # The word-level disc score saturates on inserted-word audio (insertion
    # artifact: any window covering the TTS word fires for any query), so the
    # usable Mode A signal is utterance-level: "was an insertion detected?".
    utt_stat = np.asarray([max(row) for row in blob["disc"]])
    utt_labels = np.asarray(
        [1 if it["class"] == "present" else 0 for it in cal_items]
    )
    utt_auc = round(pp.auc_score(utt_stat, utt_labels), 4)
    out["utt_gate"] = {
        "auc": utt_auc,
        "statistic": "max over candidates (sliding disc-head max)",
        "operating_points": {},
    }
    for a in target_fprs:
        thr_u, tpr_u, fpr_u = pp.threshold_at_fpr(utt_stat, utt_labels, a)
        out["utt_gate"]["operating_points"][str(a)] = {
            "tau_utt_raw": float(thr_u), "tpr": round(tpr_u, 4), "fpr": round(fpr_u, 4),
        }
    # theta for the utt-gated LM word-selection rule (b5): inject w iff
    # insertion detected AND conf(w) >= theta; F1 over calibration candidates.
    utt_det = utt_stat >= out["utt_gate"]["operating_points"][str(target_fprs[0])]["tau_utt_raw"]
    utt_det_expanded = np.repeat(utt_det, [len(row) for row in blob["disc"]])
    best5 = None
    for theta in THETA_GRID:
        injected = utt_det_expanded & (conf_flat >= theta)
        tp = float((injected & (l_all == 1)).sum())
        fp = float((injected & (l_all == 0)).sum())
        fn = float((~injected & (l_all == 1)).sum())
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if best5 is None or (f1, -fp / max(1.0, n_neg_total)) > (best5[0], -best5[1]):
            best5 = (f1, fp / max(1.0, n_neg_total), theta, rec, prec)
    out["utt_lm_select"] = {
        "theta_best": best5[2], "f1": round(best5[0], 4),
        "fpr": round(best5[1], 4), "tpr": round(best5[3], 4),
        "precision": round(best5[4], 4),
        "note": "inject w iff utterance insertion detected AND conf(w) >= theta",
    }
    log(
        f"utt gate: AUC {utt_auc} | tau_utt@{target_fprs[0]} = "
        f"{out['utt_gate']['operating_points'][str(target_fprs[0])]['tau_utt_raw']:.4f} "
        f"(TPR {out['utt_gate']['operating_points'][str(target_fprs[0])]['tpr']}) | "
        f"utt+LM theta*={best5[2]} F1={best5[0]:.4f}"
    )
    for a in target_fprs:
        thr_hi_raw, _, _ = pp.threshold_at_fpr(s_all, l_all, a)
        thr_lo_raw, _, _ = pp.threshold_at_fpr(s_all, l_all, BAND_FPR)
        p_hi = float(iso.predict(np.asarray([thr_hi_raw]))[0])
        p_lo = float(iso.predict(np.asarray([thr_lo_raw]))[0])
        curve = []
        best = None
        for theta in THETA_GRID:
            # raw-space decisions (exact calibration-split FPR control)
            injected = (s_all >= thr_hi_raw) | (
                (s_all >= thr_lo_raw) & (conf_flat >= theta)
            )
            tp = float((injected & (l_all == 1)).sum())
            fp = float((injected & (l_all == 0)).sum())
            fn = float((~injected & (l_all == 1)).sum())
            prec = tp / max(1.0, tp + fp)
            rec = tp / max(1.0, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            curve.append({
                "theta": theta, "f1": round(f1, 4),
                "fpr": round(fp / max(1.0, n_neg_total), 4),
                "tpr": round(rec, 4), "precision": round(prec, 4),
            })
            if best is None or (f1, -fp / max(1.0, n_neg_total)) > (best[0], -best[1]):
                best = (f1, fp / max(1.0, n_neg_total), theta)
        inj_g = s_all >= thr_hi_raw
        tp = float((inj_g & (l_all == 1)).sum())
        fp = float((inj_g & (l_all == 0)).sum())
        fn = float((~inj_g & (l_all == 1)).sum())
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        best_curve = next(c for c in curve if c["theta"] == best[2])
        out["per_alpha"][str(a)] = {
            "tau_hi_raw": float(thr_hi_raw), "tau_hi_prob": p_hi,
            "tau_lo_raw": float(thr_lo_raw), "tau_lo_prob": p_lo,
            "theta_best": best[2],
            "gate_only": {"f1": round(f1, 4), "fpr": round(fp / max(1.0, n_neg_total), 4),
                          "tpr": round(rec, 4)},
            "hybrid_best": best_curve,
            "theta_curve": curve,
        }
        log(
            f"hybrid tuning alpha={a}: theta*={best[2]} "
            f"F1 {out['per_alpha'][str(a)]['gate_only']['f1']} -> {best_curve['f1']} "
            f"(FPR {out['per_alpha'][str(a)]['gate_only']['fpr']} -> {best_curve['fpr']}, "
            f"TPR {out['per_alpha'][str(a)]['gate_only']['tpr']} -> {best_curve['tpr']})"
        )
    return {
        "summary": out,
        "candidate_scores": blob,
        "calibrator_iso": iso,
    }


# ---------------------------------------------------------------------------
# gate decision rules
# ---------------------------------------------------------------------------

def apply_gate(
    disc_scores: list[np.ndarray],
    bias_lists: list[list[str]],
    thr_hi_raw: float,
    conf_per_item: list[np.ndarray] | None = None,
    thr_lo_raw: float | None = None,
    theta: float | None = None,
) -> tuple[list[list[str]], dict]:
    """Apply the presence gate (and optional LM band rule) per item.

    Decisions run in RAW score space: the isotonic calibrator is a step
    function, so probability-space thresholds would undermine the
    calibrated empirical false-accept control (plateaus extend the accept
    region -- observed 24x FPR violation in smoke). The raw threshold from
    :func:`pivot_protocol.threshold_at_fpr` carries the exact
    calibration-split FPR control; the probability mapping is reporting-only.

    Args:
        disc_scores: Per-item sliding-window disc-head max scores.
        bias_lists: Per-item candidate word lists.
        thr_hi_raw: Clear-accept raw score threshold (target-FPR).
        conf_per_item: Per-item LM/context confirmation scores (hybrid only).
        thr_lo_raw: Band-entry raw score threshold (hybrid only).
        theta: Confirmation threshold (hybrid only).

    Returns:
        Tuple (per-item injected word lists, band-stat dict).
    """
    injected: list[list[str]] = []
    stats = {"n_band": 0, "n_band_rescued": 0, "n_candidates": 0, "n_injected": 0}
    hybrid = conf_per_item is not None and thr_lo_raw is not None and theta is not None
    for i, (scores, words) in enumerate(zip(disc_scores, bias_lists)):
        if len(words) == 0:
            injected.append([])
            continue
        s = np.asarray(scores, dtype=np.float64)
        keep_hi = s >= thr_hi_raw
        if hybrid:
            conf = np.asarray(conf_per_item[i], dtype=np.float64)
            band = (~keep_hi) & (s >= thr_lo_raw)
            rescued = band & (conf >= theta)
            keep = keep_hi | rescued
            stats["n_band"] += int(band.sum())
            stats["n_band_rescued"] += int(rescued.sum())
        else:
            keep = keep_hi
        injected.append([w for w, k in zip(words, keep) if k])
        stats["n_candidates"] += len(words)
        stats["n_injected"] += int(keep.sum())
    return injected, stats


def apply_car_gate(
    car_scores: list[np.ndarray],
    bias_lists: list[list[str]],
    threshold: float,
) -> list[list[str]]:
    """Apply the CAR heuristic gate at a fixed score threshold.

    Args:
        car_scores: Per-item CAR coverage scores.
        bias_lists: Per-item candidate word lists.
        threshold: CAR score threshold (target-FPR quantile).

    Returns:
        Per-item injected word lists.
    """
    injected: list[list[str]] = []
    for scores, words in zip(car_scores, bias_lists):
        keep = [w for w, s in zip(words, scores.tolist()) if s >= threshold]
        injected.append(keep)
    return injected


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def evaluate_block(
    method: str,
    pos_refs: list[list[str]],
    pos_hyps: list[list[str]],
    pos_items: list[dict],
    bias_pos: list[list[str]],
    pos_injected: list[list[str]] | None,
    anti_refs: list[list[str]],
    anti_hyps: list[list[str]],
    anti_items: list[dict],
    bias_anti: list[list[str]],
    anti_injected: list[list[str]] | None,
) -> dict:
    """Compute the pivot metric block for one method on one config.

    Metrics: hotword recall / count-aware F1 / occurrence KER / B-WER /
    U-WER / background WER on the positive set (CORRECTED references that
    contain the spoken hotword), anti-context per-item false-accept (Zhao
    2019) + background WER, pooled overall WER, and gate internals when
    injection lists are provided.

    Args:
        method: Method label (for the output dict).
        pos_refs: Corrected reference tokens (positive set).
        pos_hyps: Hypothesis word lists (positive set).
        pos_items: Positive-set metas.
        bias_pos: Per-item bias lists (positive set).
        pos_injected: Per-item injected word lists (None for b0/b1).
        anti_refs: Reference tokens (anti set; base text, no insertion).
        anti_hyps: Hypothesis word lists (anti set).
        anti_items: Anti-set metas.
        bias_anti: Per-item bias lists (anti set).
        anti_injected: Per-item injected word lists (None for b0/b1).

    Returns:
        Metrics dict including per-item arrays (for downstream CIs).
    """
    recalls, f1s, kers, pos_wers, b_wers, u_wers = [], [], [], [], [], []
    pos_eds, pos_ref_lens = [], []
    for ref, hyp, it, bl in zip(pos_refs, pos_hyps, pos_items, bias_pos):
        bias_set = set(bl)
        occ = (
            [(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
            if it.get("word") else []
        )
        rec, _prec, f1 = hotword_recall_f1(occ, ref, hyp, bias_set)
        recalls.append(rec)
        f1s.append(f1)
        kers.append(occurrence_ker(occ, hyp))
        pos_wers.append(wer(ref, hyp))
        b_wers.append(b_wer(ref, hyp, bias_set))
        u_wers.append(u_wer(ref, hyp, bias_set))
        pos_eds.append(edit_distance(ref, hyp))
        pos_ref_lens.append(len(ref))
    # anti side: per-item false-accept (a bias word of THIS item's list appears
    # in the hypothesis although the reference does not contain it)
    fa_hits, anti_wers, anti_eds, anti_ref_lens = 0, [], [], []
    from collections import Counter

    for ref, hyp, it, bl in zip(anti_refs, anti_hyps, anti_items, bias_anti):
        ref_cf = Counter(w.casefold() for w in ref)
        bias_cf = {w.casefold() for w in bl}
        if any(
            wc in bias_cf and ref_cf.get(wc, 0) == 0
            for wc in (w.casefold() for w in hyp)
        ):
            fa_hits += 1
        anti_wers.append(wer(ref, hyp))
        anti_eds.append(edit_distance(ref, hyp))
        anti_ref_lens.append(len(ref))
    anti_fa = fa_hits / max(1, len(anti_items))
    # gate internals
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
        "pos_background_wer": _mean(pos_wers),
        "b_wer": _mean(b_wers),
        "u_wer": _mean(u_wers),
        "anti_false_accept": round(float(anti_fa), 4),
        "anti_background_wer": _mean(anti_wers),
        "overall_wer": round(total_ed / max(1, total_ref), 4),
        "n_pos": len(pos_items),
        "n_anti": len(anti_items),
        **gate,
        "per_item": {
            "recall": [round(r, 4) for r in recalls],
            "f1": [round(r, 4) for r in f1s],
            "b_wer": [round(r, 4) for r in b_wers],
            "u_wer": [round(r, 4) for r in u_wers],
            "pos_wer": [round(r, 4) for r in pos_wers],
            "ker": [round(r, 4) for r in kers],
            "anti_wer": [round(r, 4) for r in anti_wers],
            "pos_ed": pos_eds,
            "pos_ref_len": pos_ref_lens,
            "anti_ed": anti_eds,
            "anti_ref_len": anti_ref_lens,
        },
    }


def select_alpha_gate(
    asr: WhisperASR,
    pos_waves: list[np.ndarray],
    pos_items: list[dict],
    pos_refs: list[list[str]],
    anti_waves: list[np.ndarray],
    anti_items: list[dict],
    anti_refs: list[list[str]],
    vocab: dict,
    n_bias: int = 10,
) -> float:
    """Pick the fusion bias magnitude on a subset grid (always-boost proxy).

    Grid criterion: positive-set hotword F1 minus anti-set false-accept rate
    (a bias strong enough to help recall must not force unspoken words).
    All biasing methods then share the selected magnitude.

    Args:
        asr: WhisperASR instance.
        pos_waves: Subset positive waveforms (first 30).
        pos_items: Subset positive metas.
        pos_refs: Subset corrected references.
        anti_waves: Subset anti waveforms (first 15).
        anti_items: Subset anti metas.
        anti_refs: Subset anti references.
        vocab: Vocab dict.
        n_bias: Bias-list size for the grid.

    Returns:
        Selected alpha_gate magnitude.
    """
    bias_pos = build_bias_lists(pos_items, vocab, n_bias, seed=31)
    bias_anti = build_bias_lists(anti_items, vocab, n_bias, seed=32)
    best = None
    for ag in ALPHA_GATE_GRID:
        hyps_pos, _ = asr.transcribe(pos_waves, bias_pos, alpha_gate=ag, batch_size=8)
        hyps_anti, _ = asr.transcribe(anti_waves, bias_anti, alpha_gate=ag, batch_size=8)
        m_pos = evaluate_block(
            "grid", pos_refs, hyps_pos, pos_items, bias_pos, None,
            [], [], [], [], None,
        )
        m_anti = evaluate_block(
            "grid", [], [], [], [], None,
            anti_refs, hyps_anti, anti_items, bias_anti, None,
        )
        key = (m_pos["hotword_f1"] - m_anti["anti_false_accept"], m_pos["hotword_f1"])
        log(f"alpha grid: alpha_gate={ag} F1={m_pos['hotword_f1']} anti_fa={m_anti['anti_false_accept']}")
        if best is None or key > best[0]:
            best = (key, ag)
    return float(best[1])


# ---------------------------------------------------------------------------
# tidy outputs
# ---------------------------------------------------------------------------

def write_tidy_csv(rows: list[dict], path: Path) -> None:
    """Write the tidy (seed, n_bias, method, metric, value) CSV.

    Args:
        rows: List of dicts with keys seed/n_bias/method/metric/value.
        path: Destination CSV path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "n_bias", "method", "metric", "value"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def collect_tidy_rows(results: dict) -> list[dict]:
    """Flatten the nested results dict into tidy CSV rows.

    Args:
        results: Nested results dict (seeds -> n -> method -> block).

    Returns:
        List of tidy row dicts (summary metrics only; per-item arrays stay
        in the JSON).
    """
    skip = {"method", "per_item", "n_pos", "n_anti"}
    rows = []
    for seed_s, n_block in results.get("seeds", {}).items():
        for n_s, methods in n_block.items():
            for method, block in methods.items():
                for k, v in block.items():
                    if k in skip or isinstance(v, (dict, list)):
                        continue
                    rows.append({"seed": seed_s, "n_bias": n_s, "method": method,
                                 "metric": k, "value": v})
    return rows


# ---------------------------------------------------------------------------
# e2e stage
# ---------------------------------------------------------------------------

def run_e2e_config(
    seed: int,
    n_bias: int,
    ctx: dict,
    subset_size: int,
    gate_fpr: float,
) -> dict:
    """Run all five methods for one (seed, bias-list size) config.

    Pipeline: bias lists (seeded) -> disc-head sliding gate scores (cached)
    + CAR scores (cached) -> first-pass hypotheses (cached) -> per-method
    Whisper decoding passes -> corrected-reference evaluation.

    Args:
        seed: Run seed (bias-list + gate-scoring RNG).
        n_bias: Bias-list size (0 = true word only).
        ctx: Shared context dict (waves/items/refs/model/asr/calibration...).
        subset_size: When n_bias >= 1000, evaluate on this many positive
            items (+ 2/3 that many anti items) to bound scoring cost.
        gate_fpr: Target FPR for the gated methods (b2/b3/b4).

    Returns:
        Dict method -> metrics block.
    """
    vocab = ctx["vocab"]
    asr = ctx["asr"]
    model = ctx["model"]
    frontend = ctx["frontend"]
    g2p = ctx["g2p"]
    templates = ctx["templates"]
    phoneme_vocab, char_vocab = ctx["phoneme_vocab"], ctx["char_vocab"]

    pos_waves, pos_items = ctx["pos_waves"], ctx["pos_items"]
    anti_waves, anti_items = ctx["anti_waves"], ctx["anti_items"]
    pos_refs, anti_refs = ctx["pos_refs"], ctx["anti_refs"]
    if n_bias >= 1000:
        k_anti = max(1, (subset_size * 2) // 3)
        pos_waves, pos_items, pos_refs = pos_waves[:subset_size], pos_items[:subset_size], pos_refs[:subset_size]
        anti_waves, anti_items, anti_refs = anti_waves[:k_anti], anti_items[:k_anti], anti_refs[:k_anti]
        log(f"N={n_bias}: subset {len(pos_items)} pos / {len(anti_items)} anti")

    # ---- bias lists (same builder as run_e2e; base-text exclusion) ---------
    bias_pos = build_bias_lists(pos_items, vocab, n_bias, seed=seed)
    bias_anti = build_bias_lists(anti_items, vocab, n_bias, seed=seed + 7919)
    nm_map = make_nm_map(vocab, bias_pos + bias_anti)
    for bl in bias_pos + bias_anti:
        for w in bl:
            if nm_map.get(w) in bl:
                alt = [d for d in vocab["distractors"] if d != w and d not in bl]
                nm_map[w] = alt[0] if alt else w

    tag = ctx.get("tag", "")
    # ---- gate scores (disc head, cached) -----------------------------------
    def _scores(set_name: str, waves: list[np.ndarray], lists: list[list[str]]):
        path = _cache_path(f"e2e_scores_s{seed}_n{n_bias}{tag}_{set_name}.json")
        if path.exists() and not ctx.get("no_cache"):
            blob = load_json(path)
            return [np.asarray(x) for x in blob["disc"]], [np.asarray(x) for x in blob["car"]]
        disc, ra = score_words_sliding(
            model, waves, lists, nm_map, frontend,
            phoneme_vocab, char_vocab, g2p, seed_base=seed + 31,
        )
        car = car_scores_sliding(waves, lists, templates, frontend, g2p)
        save_json(path, {"disc": [x.tolist() for x in disc],
                         "ra": [x.tolist() for x in ra],
                         "car": [x.tolist() for x in car]})
        log(f"N={n_bias} seed={seed}: {set_name} gate scores cached")
        return disc, car

    disc_pos, car_pos = _scores("pos", pos_waves, bias_pos)
    disc_anti, car_anti = _scores("anti", anti_waves, bias_anti)

    # ---- calibration objects ------------------------------------------------
    # raw-space thresholds (exact calibration-split FPR control; the isotonic
    # calibrator is a step function -- probability-space decisions would
    # undermine the calibrated empirical false-accept control via plateaus)
    cal_sum = ctx["calibration_summary"]
    car_thr = cal_sum["car_pivot_cal"]["operating_points"][str(gate_fpr)]["threshold"]
    hyb = ctx["hybrid_summary"]["per_alpha"][str(gate_fpr)]
    tau_hi, tau_lo, theta = hyb["tau_hi_raw"], hyb["tau_lo_raw"], hyb["theta_best"]
    alpha_gate = ctx["alpha_gate"]

    # ---- first-pass hypotheses (b0; cached, seed-independent) --------------
    hyps_pos0 = first_pass_hypotheses(asr, pos_waves, f"b0_pos_n{len(pos_items)}{tag}")
    hyps_anti0 = first_pass_hypotheses(asr, anti_waves, f"b0_anti_n{len(anti_items)}{tag}")

    def _hyps(method: str, waves, lists, set_name: str, alpha: float):
        path = _cache_path(f"hyps_{method}_s{seed}_n{n_bias}{tag}_{set_name}_a{alpha}.json")
        if path.exists() and not ctx.get("no_cache"):
            return load_json(path)
        h, _ = asr.transcribe(waves, lists, alpha_gate=alpha, batch_size=8)
        save_json(path, h)
        return h

    blocks: dict = {}
    # b0: no biasing
    blocks["b0_no_bias"] = evaluate_block(
        "b0_no_bias", pos_refs, hyps_pos0, pos_items, bias_pos, None,
        anti_refs, hyps_anti0, anti_items, bias_anti, None,
    )
    # protocol diagnostic: position offset between the mapped reference slot
    # and the first-pass hypothesis slot of the hotword (uniform-speech-rate
    # approximation noise floor for word-level B-WER; occurrence-level
    # recall/KER are position-robust counterparts).
    offsets = []
    for ref, hyp, it in zip(pos_refs, hyps_pos0, pos_items):
        w = (it.get("word") or "").lower()
        if not w or w not in ref:
            continue
        ref_idx = ref.index(w)
        hyp_idx = next((i for i, t in enumerate(hyp) if t.casefold() == w), None)
        if hyp_idx is not None:
            offsets.append(hyp_idx - ref_idx)
    blocks["b0_no_bias"]["pos_offset_diag"] = {
        "n_recalled": len(offsets),
        "mean_abs_offset": round(float(np.mean(np.abs(offsets))), 3) if offsets else None,
        "frac_zero_offset": round(float(np.mean(np.asarray(offsets) == 0)), 3) if offsets else None,
    }
    # b1: always boost
    hyps_pos1 = _hyps("b1", pos_waves, bias_pos, "pos", alpha_gate)
    hyps_anti1 = _hyps("b1", anti_waves, bias_anti, "anti", alpha_gate)
    blocks["b1_always_boost"] = evaluate_block(
        "b1_always_boost", pos_refs, hyps_pos1, pos_items, bias_pos, None,
        anti_refs, hyps_anti1, anti_items, bias_anti, None,
    )
    # b2: CAR gate (same target-FPR discipline)
    inj_pos2 = apply_car_gate(car_pos, bias_pos, car_thr)
    inj_anti2 = apply_car_gate(car_anti, bias_anti, car_thr)
    hyps_pos2 = _hyps("b2", pos_waves, inj_pos2, "pos", alpha_gate)
    hyps_anti2 = _hyps("b2", anti_waves, inj_anti2, "anti", alpha_gate)
    blocks["b2_car_gate"] = evaluate_block(
        "b2_car_gate", pos_refs, hyps_pos2, pos_items, bias_pos, inj_pos2,
        anti_refs, hyps_anti2, anti_items, bias_anti, inj_anti2,
    )
    # b3: Mode A gate-only (raw-score threshold at the target FPR)
    inj_pos3, _ = apply_gate(disc_pos, bias_pos, tau_hi)
    inj_anti3, _ = apply_gate(disc_anti, bias_anti, tau_hi)
    hyps_pos3 = _hyps("b3", pos_waves, inj_pos3, "pos", alpha_gate)
    hyps_anti3 = _hyps("b3", anti_waves, inj_anti3, "anti", alpha_gate)
    blocks["b3_modea_gate"] = evaluate_block(
        "b3_modea_gate", pos_refs, hyps_pos3, pos_items, bias_pos, inj_pos3,
        anti_refs, hyps_anti3, anti_items, bias_anti, inj_anti3,
    )
    # b4: gate + LM/context band rule (pivot hybrid)
    conf_pos = ctx["conf_e2e_pos"](pos_items, bias_pos, hyps_pos0, g2p)
    conf_anti = ctx["conf_e2e_anti"](anti_items, bias_anti, hyps_anti0, g2p)
    inj_pos4, band_pos = apply_gate(
        disc_pos, bias_pos, tau_hi,
        conf_per_item=conf_pos, thr_lo_raw=tau_lo, theta=theta,
    )
    inj_anti4, band_anti = apply_gate(
        disc_anti, bias_anti, tau_hi,
        conf_per_item=conf_anti, thr_lo_raw=tau_lo, theta=theta,
    )
    hyps_pos4 = _hyps("b4", pos_waves, inj_pos4, "pos", alpha_gate)
    hyps_anti4 = _hyps("b4", anti_waves, inj_anti4, "anti", alpha_gate)
    blocks["b4_gate_lm"] = evaluate_block(
        "b4_gate_lm", pos_refs, hyps_pos4, pos_items, bias_pos, inj_pos4,
        anti_refs, hyps_anti4, anti_items, bias_anti, inj_anti4,
    )
    blocks["b4_gate_lm"]["band_stats"] = {
        "pos": band_pos, "anti": band_anti,
        "theta": theta, "tau_hi_raw": tau_hi, "tau_lo_raw": tau_lo,
    }
    # ---- utterance-level variants (the level at which the Mode A score
    # actually discriminates: word-level saturates on inserted-word audio) ----
    hyb_sum = ctx["hybrid_summary"]
    tau_utt = hyb_sum["utt_gate"]["operating_points"][str(gate_fpr)]["tau_utt_raw"]
    theta5 = hyb_sum["utt_lm_select"]["theta_best"]

    def _utt_detect(disc: list[np.ndarray]) -> list[bool]:
        return [bool(len(s) and float(max(s.tolist())) >= tau_utt) for s in disc]

    det_pos_u, det_anti_u = _utt_detect(disc_pos), _utt_detect(disc_anti)
    # b3u: inject ALL candidates when insertion detected, else nothing
    inj_pos3u = [list(bl) if d else [] for bl, d in zip(bias_pos, det_pos_u)]
    inj_anti3u = [list(bl) if d else [] for bl, d in zip(bias_anti, det_anti_u)]
    hyps_pos3u = _hyps("b3u", pos_waves, inj_pos3u, "pos", alpha_gate)
    hyps_anti3u = _hyps("b3u", anti_waves, inj_anti3u, "anti", alpha_gate)
    blocks["b3u_modea_utt"] = evaluate_block(
        "b3u_modea_utt", pos_refs, hyps_pos3u, pos_items, bias_pos, inj_pos3u,
        anti_refs, hyps_anti3u, anti_items, bias_anti, inj_anti3u,
    )
    blocks["b3u_modea_utt"]["utt_detect"] = {
        "pos_rate": round(float(np.mean(det_pos_u)), 4),
        "anti_rate": round(float(np.mean(det_anti_u)), 4),
        "tau_utt_raw": tau_utt,
    }
    # b5: utterance gate + LM/context word selection (conf >= theta5)
    inj_pos5 = [
        [w for w, c in zip(bl, conf_pos[i].tolist()) if det_pos_u[i] and c >= theta5]
        for i, bl in enumerate(bias_pos)
    ]
    inj_anti5 = [
        [w for w, c in zip(bl, conf_anti[i].tolist()) if det_anti_u[i] and c >= theta5]
        for i, bl in enumerate(bias_anti)
    ]
    hyps_pos5 = _hyps("b5", pos_waves, inj_pos5, "pos", alpha_gate)
    hyps_anti5 = _hyps("b5", anti_waves, inj_anti5, "anti", alpha_gate)
    blocks["b5_utt_lm"] = evaluate_block(
        "b5_utt_lm", pos_refs, hyps_pos5, pos_items, bias_pos, inj_pos5,
        anti_refs, hyps_anti5, anti_items, bias_anti, inj_anti5,
    )
    blocks["b5_utt_lm"]["utt_detect"] = {
        "pos_rate": round(float(np.mean(det_pos_u)), 4),
        "anti_rate": round(float(np.mean(det_anti_u)), 4),
        "theta5": theta5, "tau_utt_raw": tau_utt,
    }
    log(
        f"N={n_bias} seed={seed}: recall "
        + " ".join(f"{m}={blocks[m]['hotword_recall']}" for m in METHODS)
        + f" | anti_fa " + " ".join(f"{m}={blocks[m]['anti_false_accept']}" for m in METHODS)
    )
    return blocks


def e2e_conf_fn(g2p_fn):
    """Build a confirmation-score function over first-pass hypotheses.

    Args:
        g2p_fn: Grapheme-to-phoneme function.

    Returns:
        Callable (items, bias_lists, hyps, g2p) -> per-item conf arrays.
    """
    def _fn(items: list[dict], bias_lists: list[list[str]],
            hyps: list[list[str]], g2p) -> list[np.ndarray]:
        cache: dict = {}
        return [
            np.asarray([pp.first_pass_confirmation(hyps[i], w, g2p, cache)
                        for w in bias_lists[i]])
            for i in range(len(items))
        ]
    return _fn


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    """Run the pivot E2E experiment suite and write results artifacts.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["protocol", "calibrate", "hybrid", "e2e", "all"])
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_DEFAULT))
    parser.add_argument("--n-sweep", default=",".join(str(n) for n in N_SWEEP_DEFAULT))
    parser.add_argument("--subset-size", type=int, default=150,
                        help="pos items when n_bias >= 1000 (anti = 2/3 of it)")
    parser.add_argument("--target-fprs", default="0.01,0.05",
                        help="calibration-report target FPRs")
    parser.add_argument("--gate-fpr", type=float, default=0.01,
                        help="target FPR for the e2e gated methods (b2/b3/b4)")
    parser.add_argument("--alpha-gate", type=float, default=None,
                        help="fixed fusion bias (skips the subset grid search)")
    parser.add_argument("--limit-pos", type=int, default=None)
    parser.add_argument("--limit-anti", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    device, gpu_name = common.get_device()
    PIVOT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s]
    n_sweep = [int(s) for s in args.n_sweep.split(",") if s]
    target_fprs = [float(s) for s in args.target_fprs.split(",") if s]
    tag_suffix = f"__{args.tag}" if args.tag else ""
    if args.quick:
        n_sweep = [5]
        args.limit_pos = args.limit_pos or 40
        args.limit_anti = args.limit_anti or 30

    log(f"device: {gpu_name}")
    vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(common.DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    from jepa_bias.models.text_tower import build_vocab

    words = sorted(
        set(vocab["core"]) | set(vocab["distractors"])
        | {w for ws in vocab.get("nm_variants", {}).values() for w in ws}
    )
    phoneme_vocab, char_vocab = build_vocab(words, g2p_fn=g2p)

    pos_waves, pos_items = scoring.load_set("e2e_pos")
    anti_waves, anti_items = scoring.load_set("e2e_anti")
    if args.limit_pos:
        pos_waves, pos_items = pos_waves[: args.limit_pos], pos_items[: args.limit_pos]
    if args.limit_anti:
        anti_waves, anti_items = anti_waves[: args.limit_anti], anti_items[: args.limit_anti]
    log(f"e2e sets: pos={len(pos_items)} anti={len(anti_items)}")

    # ---- protocol fix: corrected references (base text + spoken hotword) ---
    seg_durations = pp.load_seg_durations(common.DATA_DIR, "test")
    pos_refs = [
        pp.build_spoken_reference(it, seg_durations, audio_dur_s=float(len(w)) / 16000.0)
        for it, w in zip(pos_items, pos_waves)
    ]
    anti_refs = [tokenize_words(it["text"]) for it in anti_items]

    results: dict = {
        "meta": {
            "gpu": gpu_name, "seeds": seeds, "n_sweep": n_sweep,
            "target_fprs": target_fprs, "gate_fpr": args.gate_fpr,
            "model": "whisper-large-v3 (frozen)",
            "checkpoint_dir": args.checkpoint_dir or str(OUT_DIR / "verifier_p1_improved"),
            "quick": bool(args.quick),
        },
        "protocol": {},
        "calibration": None,
        "hybrid": None,
        "alpha_gate": None,
        "seeds": {},
    }

    # ---- protocol verification (b_tokens > 0) -------------------------------
    if args.stage in ("protocol", "all"):
        verification = {"fixed_protocol": {}, "buggy_base_text_protocol": {}}
        for seed in seeds:
            for n in n_sweep:
                bp = build_bias_lists(pos_items, vocab, n, seed=seed)
                verification["fixed_protocol"][f"s{seed}_n{n}"] = pp.b_tokens_verification(pos_refs, bp)
        base_refs = [tokenize_words(it["text"]) for it in pos_items]
        bp100 = build_bias_lists(pos_items, vocab, min(100, max(n_sweep)), seed=seeds[0])
        verification["buggy_base_text_protocol"]["base_text_refs"] = pp.b_tokens_verification(base_refs, bp100)
        verification["fix"] = (
            "reference = base tokens + hotword token at round(pos_span_s[0]/duration * n_tokens); "
            "anti-context references unchanged"
        )
        results["protocol"] = verification
        save_json(PIVOT_DIR / f"protocol_fix_verification{tag_suffix}.json", verification)
        log(f"protocol verification: fixed={verification['fixed_protocol']} "
            f"buggy={verification['buggy_base_text_protocol']['base_text_refs']}")

    # ---- model + shared assets ----------------------------------------------
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else OUT_DIR / "verifier_p1_improved"
    vcfg = VerifierConfig.from_dict(common.read_json(ckpt_dir / "history.json")["config"])
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(ckpt_dir / "checkpoint.pt", vcfg, device=device)
    model.eval()
    log(f"verifier checkpoint: {ckpt_dir}")
    frontend = scoring.make_frontend()
    import car_baseline

    templates = car_baseline.build_templates_seq(
        sorted(set(vocab["core"]) | set(vocab["distractors"])),
        voices=["piper:en_US-lessac-high", "piper:en_US-ryan-medium",
                "piper:en_US-amy-medium", "piper:en_US-danny-low"],
        frontend=frontend,
        cache_path=common.DATA_DIR / "car_templates_e2e_seq.npz",
    )
    asr = WhisperASR(common.REPO_ROOT / "models" / "whisper-large-v3", device=device)

    gate_waves, gate_items = scoring.load_set("gate")
    cal_n = (100, 100) if args.quick else (CAL_N_PRESENT, CAL_N_ABSENT)
    cal_waves, cal_items = build_pivot_calibration_set(
        vocab, pos_items, anti_items, n_present=cal_n[0], n_absent=cal_n[1],
        name="pivot_cal_quick" if args.quick else "pivot_cal",
    )
    nm_cal = make_nm_map(vocab, [[it["word"]] for it in gate_items + cal_items])

    # ---- calibration ---------------------------------------------------------
    # (stages calibrate/hybrid/e2e/all all run these -- disk caches make the
    #  repeat passes cheap, and the e2e stage needs their fitted objects)
    if args.stage in ("calibrate", "hybrid", "e2e", "all"):
        calib = calibrate_gates(
            model, gate_waves, gate_items, cal_waves, cal_items, nm_cal,
            templates, frontend, phoneme_vocab, char_vocab, g2p, target_fprs,
        )
        results["calibration"] = calib["summary"]
        save_json(PIVOT_DIR / f"calibration_summary{tag_suffix}.json", calib["summary"])
        log(f"calibration summary: {json.dumps(calib['summary']['pivot_cal_e2elen']['operating_points'])}")

    # ---- hybrid tuning -------------------------------------------------------
    iso_cand = None
    hybrid_summary = None
    if args.stage in ("hybrid", "e2e", "all"):
        cal_hyps = first_pass_hypotheses(asr, cal_waves, f"pivot_cal_n{len(cal_items)}")
        hybrid = tune_hybrid(
            model, cal_waves, cal_items, cal_hyps, vocab, nm_cal, frontend,
            phoneme_vocab, char_vocab, g2p, target_fprs,
        )
        hybrid_summary = hybrid["summary"]
        iso_cand = hybrid["calibrator_iso"]
        results["hybrid"] = hybrid_summary
        save_json(PIVOT_DIR / f"hybrid_summary{tag_suffix}.json", hybrid_summary)

    # ---- alpha_gate selection --------------------------------------------------
    alpha_gate = args.alpha_gate
    if alpha_gate is None and args.stage in ("e2e", "all"):
        k = min(30, len(pos_items))
        ka = min(15, len(anti_items))
        alpha_gate = select_alpha_gate(
            asr, pos_waves[:k], pos_items[:k], pos_refs[:k],
            anti_waves[:ka], anti_items[:ka], anti_refs[:ka], vocab,
        )
    results["alpha_gate"] = alpha_gate

    # ---- e2e sweep --------------------------------------------------------------
    if args.stage in ("e2e", "all"):
        if iso_cand is None or hybrid_summary is None:
            raise RuntimeError("stage e2e requires calibration+hybrid (use --stage all or run them first)")
        conf_fn = e2e_conf_fn(g2p)
        ctx = {
            "vocab": vocab, "asr": asr, "model": model, "frontend": frontend,
            "g2p": g2p, "templates": templates,
            "phoneme_vocab": phoneme_vocab, "char_vocab": char_vocab,
            "pos_waves": pos_waves, "pos_items": pos_items,
            "anti_waves": anti_waves, "anti_items": anti_items,
            "pos_refs": pos_refs, "anti_refs": anti_refs,
            "calibration_summary": results["calibration"],
            "hybrid_summary": hybrid_summary,
            "alpha_gate": alpha_gate, "tag": tag_suffix,
            "conf_e2e_pos": conf_fn, "conf_e2e_anti": conf_fn,
            "no_cache": args.no_cache,
        }
        for seed in seeds:
            for n in n_sweep:
                blocks = run_e2e_config(seed, n, ctx, args.subset_size, args.gate_fpr)
                results["seeds"].setdefault(str(seed), {})[str(n)] = blocks
                # incremental saves
                save_json(PIVOT_DIR / f"pivot_results{tag_suffix}.json", results)
                write_tidy_csv(collect_tidy_rows(results),
                               PIVOT_DIR / f"pivot_results{tag_suffix}_tidy.csv")
                log(f"saved seed={seed} N={n}")

        # cross-seed summary (mean +- std)
        summary: dict = {}
        for n_s, methods in {n: {} for n in n_sweep}.items():
            agg: dict = {}
            for method in METHODS:
                per_seed = [
                    results["seeds"][str(seed)][str(n)][method]
                    for seed in seeds if str(n) in results["seeds"].get(str(seed), {})
                ]
                if not per_seed:
                    continue
                keys = [k for k, v in per_seed[0].items()
                        if k not in ("method", "per_item", "band_stats", "n_pos", "n_anti")
                        and not isinstance(v, (dict, list))]
                agg[method] = {
                    k: {
                        "mean": round(float(np.mean([b[k] for b in per_seed])), 4),
                        "std": round(float(np.std([b[k] for b in per_seed])), 4),
                    }
                    for k in keys
                }
            summary[str(n_s)] = agg
        results["summary"] = summary
        save_json(PIVOT_DIR / f"pivot_results{tag_suffix}.json", results)
        write_tidy_csv(collect_tidy_rows(results),
                       PIVOT_DIR / f"pivot_results{tag_suffix}_tidy.csv")

    log(f"results -> {PIVOT_DIR / f'pivot_results{tag_suffix}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())