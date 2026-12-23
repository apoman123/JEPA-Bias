"""WS2 (multi-SOTA same-benchmark) experiment runner for the v2.0 program.

Runs the pending S2.1 / S2.3 / S2.5 experiments of
docs/V2_FULL_EXPERIMENT_PROGRAM.md on the SAME unified harness skeleton as
the v2 core comparison (proposal §6.6.5 hard clauses: same frozen
Whisper-large-v3 / same bias lists / same seeds / same anti-context /
same logits-fusion injection / same evaluate_block metrics; only the
method varies).

Stages (one process per stage; seed-parallel stages take a single --seeds):

- ``lm``       CPU. Build the char-n-gram LM word-score cache from
               LibriSpeech train-clean-100 transcripts (ws2_arms).
- ``beta``     GPU. Grid-select the LM-boost magnitude beta for the
               ``lm_shallow_fusion`` arm on a subset with the same
               F1-minus-anti-FA criterion the harness used for alpha.
- ``ctccal``   GPU. CTC-WS spotter sanity (blank-id scan + query-vs-
               distractor AUC) then hybrid 21-candidate calibration:
               score the shared hybrid split with the CTC spotter, set
               the deployment threshold as the raw-score quantile of the
               SAME negative pool the CAR word gate uses, and record
               gate-level AUC / FPR@95TPR / ECE for the S2.3 suite.
- ``s21``      GPU. Run the two Tier-1 rerun arms (``lm_shallow_fusion``,
               ``ctc_ws_gate``) on the e2e sets for --n-sweep x one seed.
               The v2 comparison arms are NOT rerun here -- their
               wave-1/wave-2 (and, for N=2000, wave-3 via the standard
               ``run_v2_core.py`` CLI) results are merged at analysis.
- ``analyze``  CPU. Merge v2 + ws2 per-seed results; emit the S2.1 /
               S2.3 / S2.5 tables (markdown + CSV) with paired-bootstrap
               CIs and exact McNemar tests (see ws2_build_tables).

The N=2000 side of S2.5 for the six v2 arms runs through the STANDARD
v2 CLI (``run_v2_core.py --stage calscore/score/b0/e2e --n-sweep 2000``);
the pool extension (ws2_arms.extend_pool via run_v2_core.effective_vocab)
and the extended CAR templates (ws2_build_ext_templates.py) make those
stages work unchanged. This runner only adds the two WS2 arms.

Result files are seed-scoped and merge-safe:
``outputs/experiments/ws2/ws2_results_s{seed}__ws2.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import run_v2_core as v2
import run_pivot_e2e as rpe
import pivot_protocol as pp
import ws2_arms as ws2
from common import DATA_DIR, OUT_DIR, log

WS2_DIR = ws2.WS2_OUT_DIR
WS2_CACHE = ws2.WS2_CACHE
# Arm list + artifact paths live in ws2_arms (shared with ws2_build_tables).
ARMS_WS2 = ws2.ARMS_WS2
LM_BETA_PATH = ws2.LM_BETA_PATH
CTC_HYB_PATH = ws2.CTC_HYB_PATH

# LM-boost grid (mirrors the alpha_gate grid convention).
BETA_GRID = (1.0, 2.0, 4.0, 8.0)


def _ws2_cache_path(name: str) -> Path:
    WS2_CACHE.mkdir(parents=True, exist_ok=True)
    return WS2_CACHE / name


def _results_path(seed: int) -> Path:
    WS2_DIR.mkdir(parents=True, exist_ok=True)
    return WS2_DIR / f"ws2_results_s{seed}__ws2.json"


def _merge_results(path: Path, seed: int, n_bias: int, blocks: dict,
                   meta_extra: dict) -> None:
    """Merge arm blocks for one (seed, N) into the seed result file.

    Args:
        path: Seed-scoped ws2 results file.
        seed: Run seed (meta).
        n_bias: Bias-list size N.
        blocks: Arm -> evaluate_block metrics.
        meta_extra: Extra meta fields to record (beta, thresholds...).
    """
    if path.exists():
        blob = v2.load_json(path)
    else:
        blob = {
            "meta": {"seed": seed, "arms_ws2": list(ARMS_WS2),
                     "deploy_fpr": v2.DEPLOY_FPR,
                     "alpha_gate": v2.ALPHA_GATE_DEFAULT,
                     "model": "whisper-large-v3 (frozen)",
                     "ctc_spotter": ws2.CTC_MODEL_DIRNAME},
            "seed_results": {},
        }
    blob["meta"].update(meta_extra)
    blob["seed_results"][str(n_bias)] = {
        **blob["seed_results"].get(str(n_bias), {}), **blocks}
    v2.save_json(path, blob)
    log(f"ws2 results merged: seed={seed} N={n_bias} arms={sorted(blocks)}")


# ---------------------------------------------------------------------------
# stage: lm
# ---------------------------------------------------------------------------

def stage_lm(args: argparse.Namespace) -> int:
    """Build/load the LM word-score cache and report pool coverage.

    Args:
        args: Parsed CLI args (``--force`` rebuilds).

    Returns:
        Exit code (always 0; raises on failure).
    """
    scores = ws2.load_or_build_lm_scores(force=args.force)
    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    pool = sorted(set(vocab["core"]) | set(vocab["distractors"])
                  | set(ws2.rare_extra_words(vocab)))
    missing = [w for w in pool if w not in scores]
    vals = np.asarray([scores[w] for w in pool if w in scores],
                      dtype=np.float64)
    log(f"lm: {len(scores)} scored words; pool={len(pool)} "
        f"missing={len(missing)}; range [{vals.min():.2f}, {vals.max():.2f}]")
    return 0


# ---------------------------------------------------------------------------
# stage: beta
# ---------------------------------------------------------------------------

def stage_beta(args: argparse.Namespace) -> int:
    """Grid-select the LM-boost magnitude for lm_shallow_fusion.

    Args:
        args: Parsed CLI args.

    Returns:
        Exit code 0.
    """
    ctx = v2.build_ctx(args, need_model=False, need_asr=True)
    lm_scores = ws2.load_or_build_lm_scores()
    beta = ws2.select_beta(
        ctx["asr"], ctx["pos_waves"][:30], ctx["pos_items"][:30],
        ctx["pos_refs"][:30], ctx["anti_waves"][:15], ctx["anti_items"][:15],
        ctx["anti_refs"][:15], ctx["vocab"], lm_scores, grid=BETA_GRID)
    out = {"beta": beta, "grid": list(BETA_GRID),
           "criterion": "hotword_f1 - anti_false_accept "
                        "(select_alpha_gate mirror)",
           "n_subset": {"pos": 30, "anti": 15}, "n_bias": 10}
    LM_BETA_PATH.parent.mkdir(parents=True, exist_ok=True)
    v2.save_json(LM_BETA_PATH, out)
    log(f"beta selected: {beta} -> {LM_BETA_PATH}")
    return 0


# ---------------------------------------------------------------------------
# stage: ctccal
# ---------------------------------------------------------------------------

def _hybrid_rows_labels(rows: list, classes: list) -> tuple[np.ndarray, np.ndarray]:
    """Flatten ragged hybrid candidate rows into scores + word-level labels.

    Args:
        rows: Ragged per-item candidate score rows.
        classes: Per-row class ("present"/"absent").

    Returns:
        Tuple (flat scores, flat labels) where a label is 1 only for the
        query position (j == 0) of a present item -- the same convention
        as run_v2_core.fit_all_gates / compute_gate_thresholds.
    """
    scores: list[float] = []
    labels: list[int] = []
    for i, row in enumerate(rows):
        present = classes[i] == "present"
        for j, v in enumerate(row):
            scores.append(float(v))
            labels.append(1 if (present and j == 0) else 0)
    return np.asarray(scores, dtype=np.float64), np.asarray(labels)


def _negative_pool(s_word: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return the CAR-word-gate negative pool from flat scores + labels.

    Mirrors run_v2_core.compute_gate_thresholds: every candidate EXCEPT
    the query position of a present item is a negative (distractors are
    always negative; the absent-item query is negative too).

    Args:
        s_word: Flat candidate scores.
        labels: Flat word-level labels (1 = present query).

    Returns:
        Flat array of negative-pool scores.
    """
    return s_word[labels == 0]


def _blank_scan(model, processor, device: str, waves: list,
                cand_words: list, classes: list) -> tuple[int, dict]:
    """Pick the CTC blank id empirically on the calibration sanity subset.

    The frame posteriors do not depend on the blank id, so ONE forward pass
    per item is shared across all candidate blank ids; each candidate gets
    a Viterbi DP + query-vs-distractor AUC on the first 40 hybrid rows.
    Selecting on the CALIBRATION split (gate-block words, never e2e blocks)
    is legitimate configuration, and every candidate AUC is recorded for
    honesty.

    Args:
        model: Wav2Vec2ForCTC (eval).
        processor: Wav2Vec2Processor.
        device: Torch device.
        waves: Sanity-subset waveforms (first 40 hybrid rows).
        cand_words: Per-row candidate word lists (same subset).
        classes: Per-row class labels (same subset).

    Returns:
        Tuple (best blank id, {candidate id: sanity AUC} scan log).
    """
    import torch

    vocab_size = int(getattr(model.config, "vocab_size", 0)) or 32
    # Scan EVERY vocab id: the fairseq-derived 960h blank may be any token
    # (pad/unk/special/char), and a wrong blank collapses the DP so its
    # query-vs-distractor AUC lands near 0.5 -- the scan is decisive and
    # cheap (the forward passes are shared across candidates).
    candidates = set(range(vocab_size))

    # one forward pass per item, shared across blank candidates
    char_rows = [ws2._word_char_ids(processor, words)
                 for words in cand_words]
    logps = [torch.log_softmax(_ctc_logits(model, processor, device, wav),
                               dim=-1).numpy() for wav in waves]

    scan: dict[str, float] = {}
    best: tuple[float, int] = (-1.0, 0)
    for blank_id in sorted(candidates):
        rows = [ws2.ctc_alignment_scores(logp, char_ids, lens, blank_id)
                for logp, (char_ids, lens) in zip(logps, char_rows)]
        s, l = _hybrid_rows_labels(rows, classes)
        auc = pp.auc_score(s, l)
        scan[str(blank_id)] = round(float(auc), 4)
        log(f"ctc blank scan: blank_id={blank_id} sanity AUC={auc:.4f}")
        if auc > best[0]:
            best = (float(auc), blank_id)
    return best[1], scan


def stage_ctccal(args: argparse.Namespace) -> int:
    """CTC spotter sanity + hybrid calibration for the ctc_ws_gate arm.

    Args:
        args: Parsed CLI args (``--force`` rescores the hybrid split).

    Returns:
        Exit code 0.

    Raises:
        RuntimeError: When the best sanity AUC is degenerate (< 0.6),
            i.e. the spotter signal is broken -- fail loudly instead of
            running garbage arms.
    """
    ctx = v2.build_ctx(args, need_model=False, need_asr=False)
    device = ctx["device"]
    model, processor = ws2.load_ctc(device=device)

    hyb = v2.hybrid_blob(ctx)
    cand_words = [list(row) for row in hyb["cand_words"]]
    classes = hyb.get("classes") or v2._pivot_cal_classes(ctx["tag"])
    if len(classes) != len(hyb["disc"]):
        raise RuntimeError(
            f"hybrid class length mismatch: {len(classes)} vs "
            f"{len(hyb['disc'])}")
    idx = v2.cal_subset_indices(ctx["cal_items"], 400, 400)
    cal_waves = [ctx["cal_waves"][i] for i in idx]

    # sanity: blank-id scan + query-vs-distractor separation on 40 rows
    blank_id, scan = _blank_scan(model, processor, device, cal_waves[:40],
                                 cand_words[:40], classes[:40])
    sanity_rows = []
    for wav, words in zip(cal_waves[:40], cand_words[:40]):
        sanity_rows.append(_score_one(model, processor, device, wav, words,
                                      blank_id))
    s_san, l_san = _hybrid_rows_labels(sanity_rows, classes[:40])
    auc_san = float(pp.auc_score(s_san, l_san))
    log(f"ctc sanity: blank_id={blank_id} AUC(query-vs-distractor)="
        f"{auc_san:.4f} scan={scan}")
    if auc_san < 0.6:
        raise RuntimeError(
            f"CTC spotter sanity failed: AUC={auc_san:.4f} < 0.6 "
            f"(blank_id={blank_id}, scan={scan})")

    # full hybrid scoring (cached; resumable)
    cache = _ws2_cache_path("ctc_hybrid_scores.json")
    if cache.exists() and not args.force:
        blob = v2.load_json(cache)
        rows = [np.asarray(r, dtype=np.float64) for r in blob["rows"]]
        if len(rows) != len(cand_words):
            raise RuntimeError("ctc hybrid cache length mismatch; --force")
    else:
        rows = []
        for wav, words in zip(cal_waves, cand_words):
            rows.append(_score_one(model, processor, device, wav, words,
                                   blank_id))
        v2.save_json(cache, {"rows": [[float(v) for v in r] for r in rows],
                             "blank_id": blank_id})
        log(f"ctc hybrid scores cached -> {cache}")

    s_word, lab_word = _hybrid_rows_labels(rows, classes)
    # deployment threshold: SAME negative pool + raw-quantile rule as the
    # CAR word gate (condition alignment: same split, same negatives,
    # same target FPR; only the score signal differs).
    neg = _negative_pool(s_word, lab_word)
    thr = float(np.quantile(neg, 1.0 - v2.DEPLOY_FPR))
    thr05 = float(np.quantile(neg, 0.95))
    fit = rpe.fit_calibration(s_word, lab_word, list(args.target_fprs))
    metrics = v2._gate_summary(s_word, lab_word, fit, tuple(args.target_fprs),
                               v2._reliability_bins(fit["calibrator_iso"],
                                                    s_word, lab_word))
    out = {
        "model": ws2.CTC_MODEL_DIRNAME, "blank_id": int(blank_id),
        "blank_scan_auc": scan, "sanity_auc": round(auc_san, 4),
        "threshold_deploy_fpr": round(thr, 6),
        "threshold_005": round(thr05, 6),
        "n_negatives": int(len(neg)),
        "length_norm": True,
        "metrics": {k: v for k, v in metrics.items() if k != "reliability"},
        "metrics_reliability": metrics.get("reliability"),
    }
    CTC_HYB_PATH.parent.mkdir(parents=True, exist_ok=True)
    v2.save_json(CTC_HYB_PATH, out)
    log(f"ctc hybrid calibrated: thr={thr:.4f} AUC={metrics['auc']} "
        f"FPR@95TPR={metrics['fpr_at_95tpr']} -> {CTC_HYB_PATH}")
    return 0


def _ctc_logits(model, processor, device: str, wav: np.ndarray) -> "torch.Tensor":
    """Forward one waveform through the CTC spotter; return float32 logits.

    Mirrors whisper_asr.transcribe's processor-kwarg fallback (new
    transformers ``audio=`` vs older ``raw_speech=``) and casts the
    features to the model dtype (fp16 weights + fp32 mel would raise).

    Args:
        model: Wav2Vec2ForCTC (eval, on ``device``).
        processor: Wav2Vec2Processor.
        device: Torch device string.
        wav: 16 kHz float32 waveform.

    Returns:
        Logits tensor (T, V) in float32 on the CPU.
    """
    import torch

    arr = np.asarray(wav, dtype=np.float32)
    try:
        inputs = processor(audio=arr, sampling_rate=16000,
                           return_tensors="pt")
    except (TypeError, ValueError):
        inputs = processor(raw_speech=arr, sampling_rate=16000,
                           return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    if "input_values" in inputs:
        inputs["input_values"] = inputs["input_values"].to(
            next(model.parameters()).dtype)
    with torch.inference_mode():
        return model(**inputs).logits[0].float().cpu()


def _score_one(model, processor, device: str, wav: np.ndarray,
               words: list, blank_id: int) -> np.ndarray:
    """CTC length-normalized alignment scores for one utterance's words.

    Args:
        model: Wav2Vec2ForCTC (eval, on ``device``).
        processor: Wav2Vec2Processor.
        device: Torch device string.
        wav: 16 kHz float32 waveform.
        words: Candidate words for this utterance.
        blank_id: CTC blank token id.

    Returns:
        Per-word score array (mean log-prob per character).
    """
    logp = torch.log_softmax(_ctc_logits(model, processor, device, wav),
                             dim=-1).numpy()
    char_ids, lens = ws2._word_char_ids(processor, words)
    scores = ws2.ctc_alignment_scores(logp, char_ids, lens, blank_id)
    return scores / np.maximum(lens, 1)


# ---------------------------------------------------------------------------
# WS2 arm execution (shared by s21)
# ---------------------------------------------------------------------------

def _ctc_e2e_scores(seed: int, n_bias: int, set_name: str,
                    bias_lists: list, waves: list, device: str,
                    blank_id: int) -> list:
    """CTC spotter scores for one (seed, N, set), cached ragged.

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        set_name: "pos" or "anti".
        bias_lists: Per-item bias lists.
        waves: Utterance waveforms (aligned with bias_lists).
        device: Torch device.
        blank_id: CTC blank id -- MUST be the one resolved by --stage
            ctccal so calibration and e2e scoring stay consistent.

    Returns:
        Ragged list of per-item score arrays.
    """
    path = _ws2_cache_path(f"ctc_e2e_s{seed}_n{n_bias}__{set_name}.json")
    if path.exists():
        blob = v2.load_json(path)
        if int(blob.get("blank_id", blank_id)) != blank_id:
            raise RuntimeError(
                f"ctc e2e cache blank_id mismatch for seed={seed} "
                f"N={n_bias} set={set_name}; delete the cache or rerun "
                "ctccal consistently")
        return [np.asarray(r, dtype=np.float64) for r in blob["rows"]]
    model, processor = ws2.load_ctc(device=device)
    rows = []
    for wav, words in zip(waves, bias_lists):
        if words:
            rows.append(_score_one(model, processor, device, wav, words,
                                   blank_id))
        else:
            rows.append(np.zeros(0))
    v2.save_json(path, {"blank_id": int(blank_id),
                        "rows": [[float(v) for v in r] for r in rows]})
    log(f"ctc e2e scores cached: seed={seed} N={n_bias} set={set_name}")
    return rows


def _first_pass(asr, waves: list, set_name: str) -> list:
    """Unbiased first-pass hypotheses, reusing the v2 b0 cache.

    The b0 cache keys (``b0_{set}_n{k}__v2``) are seed- and N-independent
    (same waveforms, no biasing), so the wave-1/2/3 caches hit directly;
    a miss computes once and stores under the same key v2 would use.

    Args:
        asr: WhisperASR instance.
        waves: Utterance waveforms.
        set_name: "pos" or "anti".

    Returns:
        List of hypothesis word lists.
    """
    return rpe.first_pass_hypotheses(asr, waves,
                                     f"b0_{set_name}_n{len(waves)}__v2")


def _hyps_cached(asr, arm_tag: str, seed: int, n_bias: int, set_name: str,
                 waves: list, lists: list, alpha: float,
                 weights: list | None, hyps_first: list) -> list:
    """Decode one ws2 arm/set with a disk cache; empty injection -> b0.

    Args:
        asr: WhisperASR instance.
        arm_tag: Cache-name fragment ("ws2lm" / "ws2ctc").
        seed: Run seed.
        n_bias: Bias-list size N.
        set_name: "pos" or "anti".
        waves: Utterance waveforms.
        lists: Per-item injection (or full bias) lists.
        alpha: Fusion magnitude (beta for LM-SF, alpha_gate for CTC).
        weights: Optional per-item word weights (LM-SF arm).
        hyps_first: First-pass hypotheses for the empty-injection case.

    Returns:
        Hypothesis word lists.
    """
    path = _ws2_cache_path(
        f"hyps_{arm_tag}_s{seed}_n{n_bias}__{set_name}_a{alpha:g}.json")
    if path.exists():
        return v2.load_json(path)
    if not any(lists):
        hyps = hyps_first  # empty injection == unbiased first pass
    else:
        hyps, _t = asr.transcribe(waves, lists, alpha_gate=alpha,
                                  batch_size=8, word_weights_per_item=weights)
    v2.save_json(path, hyps)
    return hyps


def run_ws2_arms(seed: int, n_bias: int, ctx: dict, beta: float,
                 ctc_thr: float, device: str, blank_id: int) -> dict:
    """Evaluate the two WS2 arms for one (seed, N); return {arm: block}.

    Condition matching with the v2 arms: identical bias lists (same
    seeded protocol via run_v2_core.bias_lists_for), identical subsets,
    identical fusion magnitude for the gated arm (ALPHA_GATE_DEFAULT),
    identical evaluate_block metrics. The LM arm is ungated (full-list
    LM-weighted boost, mirroring always_boost's gate-internal handling).

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        ctx: Shared context (with "lm_scores" attached).
        beta: LM-boost magnitude for lm_shallow_fusion.
        ctc_thr: CTC deployment threshold (raw-score quantile).
        device: Torch device for the CTC spotter.
        blank_id: CTC blank id from --stage ctccal.

    Returns:
        Dict arm -> evaluate_block metrics (with per_item).
    """
    asr = ctx["asr"]
    k_pos, k_anti = v2.subset_for(n_bias, len(ctx["pos_waves"]),
                                  len(ctx["anti_waves"]))
    pos_w, anti_w = ctx["pos_waves"][:k_pos], ctx["anti_waves"][:k_anti]
    pos_items, anti_items = ctx["pos_items"][:k_pos], ctx["anti_items"][:k_anti]
    pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
    bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n_bias, ctx)
    bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]

    hyps_pos0 = _first_pass(asr, pos_w, "pos")
    hyps_anti0 = _first_pass(asr, anti_w, "anti")

    blocks: dict = {}

    # --- arm 1: LM shallow fusion (ungated full-list LM-weighted boost) ---
    ww_pos = [ws2.lm_rel_weights(bl, ctx["lm_scores"]) for bl in bias_pos]
    ww_anti = [ws2.lm_rel_weights(bl, ctx["lm_scores"]) for bl in bias_anti]
    lm_pos = _hyps_cached(asr, "ws2lm", seed, n_bias, "pos", pos_w,
                          bias_pos, beta, ww_pos, hyps_pos0)
    lm_anti = _hyps_cached(asr, "ws2lm", seed, n_bias, "anti", anti_w,
                           bias_anti, beta, ww_anti, hyps_anti0)
    blocks["lm_shallow_fusion"] = rpe.evaluate_block(
        "lm_shallow_fusion", pos_refs, lm_pos, pos_items, bias_pos,
        None, anti_refs, lm_anti, anti_items, bias_anti, None)

    # --- arm 2: CTC-WS spotter gate (word-level, same fusion path) ---
    ctc_pos = _ctc_e2e_scores(seed, n_bias, "pos", bias_pos, pos_w, device,
                              blank_id)
    ctc_anti = _ctc_e2e_scores(seed, n_bias, "anti", bias_anti, anti_w,
                               device, blank_id)
    inj_pos = [[w for w, s in zip(bl, row) if s >= ctc_thr]
               for bl, row in zip(bias_pos, ctc_pos)]
    inj_anti = [[w for w, s in zip(bl, row) if s >= ctc_thr]
                for bl, row in zip(bias_anti, ctc_anti)]
    ctc_h_pos = _hyps_cached(asr, "ws2ctc", seed, n_bias, "pos", pos_w,
                             inj_pos, v2.ALPHA_GATE_DEFAULT, None,
                             hyps_pos0)
    ctc_h_anti = _hyps_cached(asr, "ws2ctc", seed, n_bias, "anti", anti_w,
                              inj_anti, v2.ALPHA_GATE_DEFAULT, None,
                              hyps_anti0)
    blocks["ctc_ws_gate"] = rpe.evaluate_block(
        "ctc_ws_gate", pos_refs, ctc_h_pos, pos_items, bias_pos, inj_pos,
        anti_refs, ctc_h_anti, anti_items, bias_anti, inj_anti)

    log(f"ws2 arms seed={seed} N={n_bias}: "
        f"lm_f1={blocks['lm_shallow_fusion']['hotword_f1']:.4f} "
        f"lm_anti_fa={blocks['lm_shallow_fusion']['anti_false_accept']:.4f} | "
        f"ctc_f1={blocks['ctc_ws_gate']['hotword_f1']:.4f} "
        f"ctc_anti_fa={blocks['ctc_ws_gate']['anti_false_accept']:.4f}")
    return blocks


# ---------------------------------------------------------------------------
# stage: s21
# ---------------------------------------------------------------------------

def stage_s21(args: argparse.Namespace) -> int:
    """Run the WS2 Tier-1 rerun arms over --n-sweep for ONE seed.

    Args:
        args: Parsed CLI args (seeds must be a single seed; parallel-safe).

    Returns:
        Exit code 0.

    Raises:
        RuntimeError: On multiple seeds or missing calibration artifacts.
    """
    if len(args.seeds) != 1:
        raise RuntimeError(
            "stage s21 runs one seed per process (parallel-safe); got "
            f"{args.seeds}")
    seed = args.seeds[0]
    if not LM_BETA_PATH.exists() or not CTC_HYB_PATH.exists():
        raise RuntimeError("run --stage beta and --stage ctccal first")
    beta = float(v2.load_json(LM_BETA_PATH)["beta"])
    ctc_blob = v2.load_json(CTC_HYB_PATH)
    ctc_thr = float(ctc_blob["threshold_deploy_fpr"])
    blank_id = int(ctc_blob["blank_id"])

    ctx = v2.build_ctx(args, need_model=False, need_asr=True)
    ctx["alpha_gate"] = v2.ALPHA_GATE_DEFAULT
    ctx["lm_scores"] = ws2.load_or_build_lm_scores()
    device = ctx["device"]
    path = _results_path(seed)
    for n_bias in args.n_sweep:
        blocks = run_ws2_arms(seed, n_bias, ctx, beta, ctc_thr, device,
                              blank_id)
        _merge_results(path, seed, n_bias, blocks,
                       {"lm_beta": beta, "ctc_threshold": ctc_thr,
                        "ctc_blank_id": blank_id})
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse CLI args (build_ctx-compatible names + ws2 additions).

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True,
                        choices=("lm", "beta", "ctccal", "s21", "analyze"))
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=list(v2.SEEDS_DEFAULT))
    parser.add_argument("--n-sweep", type=int, nargs="+",
                        default=[0, 100, 500, 1000])
    parser.add_argument("--target-fprs", type=float, nargs="+",
                        default=[0.01, 0.05])
    parser.add_argument("--tag", default="v2")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--limit-pos", type=int, default=None)
    parser.add_argument("--limit-anti", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


STAGES = {
    "lm": stage_lm,
    "beta": stage_beta,
    "ctccal": stage_ctccal,
    "s21": stage_s21,
}


def main() -> int:
    """Dispatch the requested stage.

    Returns:
        Exit code.
    """
    args = _parse_args()
    if args.stage == "analyze":
        import ws2_build_tables
        return ws2_build_tables.main(args)
    return STAGES[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())