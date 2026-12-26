"""WS2 (unified-harness baseline comparison) experiment runner for the v2.0 program.

Naming note (baseline audit §5 P0 / WS-C C1): arm KEYS ``lm_shallow_fusion``
and ``ctc_ws_gate`` are frozen; DISPLAY names are "LM-weighted static
hotword boosting (ungated)" and "off-the-shelf CTC spotter-score gate
(CTC-WS-inspired)" respectively (see ws2_arms.ARM display mapping and
run_v2_core.ARM_DISPLAY_NAMES). Neither arm supports a "beats <paper
method>" claim; see ws2_arms docstring for the mandatory disclosures.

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
- ``dvpa``     GPU. DVPA calibration (``dvpa_conf_gate`` arm): score the
               shared hybrid split with the paper's §2.3 length-adjusted
               statistic (best-path CTC log-confidence - log(k_i);
               Lin et al., Proc. Interspeech 2025), sanity-gate the spotter
               mechanism, set log(tau) as the raw-quantile of the SAME
               negative pool, record gate-level metrics -> dvpa_hybrid.json.
               Requires --stage ctccal first (blank_id source).
- ``dvpa_e2e`` GPU. Run the ``dvpa_conf_gate`` arm on the e2e sets for
               --n-sweep x one seed (mirrors s21's discipline; additive --
               merges into the same seed-scoped result file).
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
from jepa_bias.integration import dyn_vocab as dvpa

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


def _char_cer(hyp: str, ref: str) -> float:
    """Character error rate (Levenshtein distance / len(ref)).

    Args:
        hyp: Hypothesis string (already filtered to comparable chars).
        ref: Reference string; empty refs score 1.0.

    Returns:
        CER as a float in [0, inf).
    """
    if not ref:
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, ch in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ch != h)))
        prev = cur
    return prev[-1] / len(ref)


def _blank_scan(model, processor, device: str, waves: list,
                refs: list) -> tuple[int, dict]:
    """Pick the CTC blank id by greedy-decode coherence on sanity rows.

    One argmax pass per row (blank-independent); each candidate blank gets
    a mean character error rate against the base transcript after repeat
    collapse + blank removal. The fairseq-derived blank yields coherent
    text; wrong blanks leave special-token garbage (probe-verified on
    960h: blank=0 decodes coherently, 1/2/3 do not). Selection is
    decisive and cheap -- unlike query-vs-distractor AUC, which is near
    chance for EVERY candidate on this benchmark and therefore selects
    on noise (the earlier AUC scan picked blank=1 over the coherent 0).

    Args:
        model: Wav2Vec2ForCTC (eval).
        processor: Wav2Vec2Processor.
        device: Torch device.
        waves: Sanity-subset waveforms.
        refs: Base-transcript text per row (same subset).

    Returns:
        Tuple (best blank id, {candidate id: mean CER} scan log).
    """
    import re

    vocab_size = int(getattr(model.config, "vocab_size", 0)) or 32
    id2tok = processor.tokenizer.convert_ids_to_tokens

    def _strip(s: str) -> str:
        return re.sub(r"[^A-Z']", "", s.upper())

    refs_c = [_strip(str(t)) for t in refs]
    hyp_ids = [_ctc_logits(model, processor, device, wav)
               .argmax(-1).numpy().tolist() for wav in waves]

    scan: dict[str, float] = {}
    best: tuple[float, int] = (2.0, 0)
    for blank_id in range(vocab_size):
        cers = []
        for ids, ref_c in zip(hyp_ids, refs_c):
            if not ref_c:
                continue
            out, last = [], None
            for t in ids:
                if t == last:
                    continue
                last = t
                if t != blank_id:
                    out.append(id2tok(int(t)))
            cers.append(_char_cer(_strip("".join(out)), ref_c))
        cer = float(np.mean(cers)) if cers else 1.0
        scan[str(blank_id)] = round(cer, 4)
        if cer < best[0]:
            best = (cer, blank_id)
    log(f"ctc blank scan (decode CER): best blank_id={best[1]} "
        f"CER={best[0]:.4f}")
    return best[1], scan


def stage_ctccal(args: argparse.Namespace) -> int:
    """CTC spotter sanity + hybrid calibration for the ctc_ws_gate arm.

    Args:
        args: Parsed CLI args (``--force`` rescores the hybrid split).

    Returns:
        Exit code 0.

    Raises:
        RuntimeError: When the blank decode is incoherent (best scan CER
            > 0.75) or the per-row spoken-vs-random control AUC is
            < 0.65 (probe-verified real signal: 0.838 mean / 0.58 min),
            i.e. the spotter MECHANISM is broken -- fail loudly instead
            of running garbage arms. The pooled query-vs-distractor AUC
            is RECORDED, NOT GATED: probe-verified on this benchmark,
            off-the-shelf base-960h alignment scores are weak (pooled
            AUC ~0.51-0.57 for every normalization variant; within-row
            query rank median 8.5/21). The arm still runs with an
            FPR-controlled threshold and reports the weak signal
            honestly.
    """
    import re

    import torch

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

    # sanity 1: blank-id selection by greedy-decode coherence (CER scan
    # against the base transcripts; decisive -- the AUC-based selection
    # this replaced picked blank=1 over the coherent blank=0 on noise).
    refs = [str(ctx["cal_items"][i].get("text", "")) for i in idx[:40]]
    blank_id, scan = _blank_scan(model, processor, device, cal_waves[:40],
                                 refs)
    best_cer = min(scan.values()) if scan else 2.0
    log(f"ctc sanity: blank_id={blank_id} decode CER={best_cer:.4f}")
    if best_cer > 0.75:
        raise RuntimeError(
            f"CTC blank sanity failed: best decode CER={best_cer:.4f} "
            f"> 0.75 (blank_id={blank_id}, scan={scan})")

    # sanity 2 (mechanism control): base-transcript words (spoken) must
    # out-score random pool words (absent) WITHIN each utterance. Two
    # probe-verified design choices: (a) per-row statistic -- flat
    # pooling across rows is swamped by utterance-level score scale
    # (pooled 0.546 vs per-row 0.838 on the same 40 rows); (b) spoken
    # positives = ALL transcript words len>=2, NOT pool-filtered -- the
    # pool filter leaves ~1 positive/row (sparse, noisy: probe A mean
    # 0.55) while all-words gives ~7.6/row (probe B: mean 0.838,
    # median 0.849, all 40 rows >= 0.58). Gate 0.65 catches a broken
    # mechanism (wrong blank -> ~0.5) with margin over the real signal.
    ctrl_aucs: list = []
    pool_words = sorted(set(ctx["vocab"]["core"]))
    rng = np.random.default_rng(0)
    for wav, ref in zip(cal_waves[:40], refs):
        logp = torch.log_softmax(_ctc_logits(model, processor, device, wav),
                                 dim=-1).numpy()
        spoken = [w for w in re.findall(r"[a-z']{2,}", ref.lower())][:8]
        if not spoken:
            continue
        sset = set(spoken)
        rnd = [w for w in rng.choice(pool_words, size=8, replace=False)
               if w not in sset]
        if not rnd:
            continue
        words = spoken + rnd
        char_ids, lens = ws2._word_char_ids(processor, words)
        raw = ws2.ctc_alignment_scores(logp, char_ids, lens, blank_id)
        ctrl_aucs.append(float(pp.auc_score(
            raw, np.array([1] * len(spoken) + [0] * len(rnd)))))
    auc_ctrl = float(np.mean(ctrl_aucs)) if ctrl_aucs else 0.5
    log(f"ctc sanity: spoken-vs-random per-row control AUC={auc_ctrl:.4f} "
        f"(rows={len(ctrl_aucs)}; min={min(ctrl_aucs):.3f})"
        if ctrl_aucs else
        "ctc sanity: WARNING no control rows; skipping spoken-vs-random "
        "gate")
    if len(ctrl_aucs) < 5:
        # Sparse transcript/pool overlap is a data quirk, not a broken
        # mechanism; the decode-CER gate above still covers the mechanism.
        log("ctc sanity: WARNING control rows < 5; skipping spoken-vs-"
            "random gate")
    elif auc_ctrl < 0.65:
        raise RuntimeError(
            f"CTC spotter mechanism sanity failed: mean per-row spoken-"
            f"vs-random control AUC={auc_ctrl:.4f} < 0.65 "
            f"(blank_id={blank_id})")

    # sanity 3 (RECORDED, not gated): pooled query-vs-distractor AUC on
    # length-normalized scores -- the honest weakness probe.
    sanity_rows = []
    for wav, words in zip(cal_waves[:40], cand_words[:40]):
        sanity_rows.append(_score_one(model, processor, device, wav, words,
                                      blank_id))
    s_san, l_san = _hybrid_rows_labels(sanity_rows, classes[:40])
    auc_san = float(pp.auc_score(s_san, l_san))
    log(f"ctc sanity: pooled query-vs-distractor AUC={auc_san:.4f} "
        f"(recorded; weak signal expected, threshold is FPR-controlled)")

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
        "blank_scan_cer": scan, "sanity_auc": round(auc_san, 4),
        "control_auc_per_row": round(auc_ctrl, 4),
        "control_rows": int(len(ctrl_aucs)),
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
    import torch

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
# stage: dvpa / dvpa_e2e (DVPA confidence-activated phrase gate arm)
# ---------------------------------------------------------------------------
# Mechanism + paper citations: src/jepa_bias/integration/dyn_vocab.py
# (section header) and docs/DVPA_ARM_NOTES.md. Arm scoping: EN-only
# (wav2vec2-base-960h is an English model); the paper's trained bias
# module (§2.1-2.2) is out of scope under the frozen-backbone clause.

def _dvpa_stat_one(model, processor, device: str, wav: np.ndarray,
                   words: list, blank_id: int) -> np.ndarray:
    """DVPA §2.3 decision statistic per candidate word for one utterance.

    Mirrors ``_score_one``'s plumbing but keeps the RAW best-path CTC
    log-confidence and applies the paper's §2.3 length-scaled threshold
    adjustment (s_i = logconf_i - log(k_i); fire iff P(path) > k_i * tau)
    instead of the CTC-WS per-char mean normalization.

    Args:
        model: Wav2Vec2ForCTC (eval, on ``device``).
        processor: Wav2Vec2Processor.
        device: Torch device string.
        wav: 16 kHz float32 waveform.
        words: Candidate words for this utterance.
        blank_id: CTC blank token id (from --stage ctccal).

    Returns:
        Per-word DVPA statistic array (raw path log-conf minus log length).
    """
    import torch

    logp = torch.log_softmax(_ctc_logits(model, processor, device, wav),
                             dim=-1).numpy()
    char_ids, lens = ws2._word_char_ids(processor, words)
    logconf = dvpa.dvpa_path_confidences(logp, char_ids, lens, blank_id)
    return dvpa.dvpa_length_adjusted(logconf, lens)


def _dvpa_e2e_scores(seed: int, n_bias: int, set_name: str,
                     bias_lists: list, waves: list, device: str,
                     blank_id: int) -> list:
    """DVPA statistics for one (seed, N, set), cached ragged.

    Mirrors ``_ctc_e2e_scores``; blank_id MUST be the one recorded by
    --stage dvpa (itself sourced from --stage ctccal) so calibration and
    e2e scoring stay consistent.

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        set_name: "pos" or "anti".
        bias_lists: Per-item bias lists.
        waves: Utterance waveforms (aligned with bias_lists).
        device: Torch device.
        blank_id: CTC blank id.

    Returns:
        Ragged list of per-item statistic arrays.
    """
    path = _ws2_cache_path(f"dvpa_e2e_s{seed}_n{n_bias}__{set_name}.json")
    if path.exists():
        blob = v2.load_json(path)
        if int(blob.get("blank_id", blank_id)) != blank_id:
            raise RuntimeError(
                f"dvpa e2e cache blank_id mismatch for seed={seed} "
                f"N={n_bias} set={set_name}; delete the cache or rerun "
                "dvpa consistently")
        return [np.asarray(r, dtype=np.float64) for r in blob["rows"]]
    model, processor = ws2.load_ctc(device=device)
    rows = []
    for wav, words in zip(waves, bias_lists):
        if words:
            rows.append(_dvpa_stat_one(model, processor, device, wav, words,
                                       blank_id))
        else:
            rows.append(np.zeros(0))
    v2.save_json(path, {"blank_id": int(blank_id),
                        "rows": [[float(v) for v in r] for r in rows]})
    log(f"dvpa e2e scores cached: seed={seed} N={n_bias} set={set_name}")
    return rows


def _run_dvpa_arm(seed: int, n_bias: int, ctx: dict, log_tau: float,
                  device: str, blank_id: int) -> dict:
    """Evaluate the dvpa_conf_gate arm for one (seed, N); return {arm: block}.

    Condition matching with the v2/ws2 arms: identical bias lists (same
    seeded protocol via run_v2_core.bias_lists_for), identical subsets,
    identical fusion magnitude (ALPHA_GATE_DEFAULT), identical
    evaluate_block metrics -- only the gate decision rule differs (DVPA
    §2.3 length-scaled threshold on the hybrid-calibrated log_tau).

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        ctx: Shared context (with "asr" attached).
        log_tau: Deploy log(tau) from --stage dvpa.
        device: Torch device for the CTC spotter.
        blank_id: CTC blank id from --stage dvpa.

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

    dv_pos = _dvpa_e2e_scores(seed, n_bias, "pos", bias_pos, pos_w, device,
                              blank_id)
    dv_anti = _dvpa_e2e_scores(seed, n_bias, "anti", bias_anti, anti_w,
                               device, blank_id)
    inj_pos = dvpa.dvpa_injected_lists(bias_pos, dv_pos, log_tau)
    inj_anti = dvpa.dvpa_injected_lists(bias_anti, dv_anti, log_tau)
    dv_h_pos = _hyps_cached(asr, "ws2dvpa", seed, n_bias, "pos", pos_w,
                            inj_pos, v2.ALPHA_GATE_DEFAULT, None, hyps_pos0)
    dv_h_anti = _hyps_cached(asr, "ws2dvpa", seed, n_bias, "anti", anti_w,
                             inj_anti, v2.ALPHA_GATE_DEFAULT, None,
                             hyps_anti0)
    block = rpe.evaluate_block(
        "dvpa_conf_gate", pos_refs, dv_h_pos, pos_items, bias_pos, inj_pos,
        anti_refs, dv_h_anti, anti_items, bias_anti, inj_anti)
    log(f"dvpa arm seed={seed} N={n_bias}: "
        f"f1={block['hotword_f1']:.4f} "
        f"anti_fa={block['anti_false_accept']:.4f} "
        f"inj_pos={sum(len(x) for x in inj_pos)} "
        f"inj_anti={sum(len(x) for x in inj_anti)}")
    return {"dvpa_conf_gate": block}


def stage_dvpa(args: argparse.Namespace) -> int:
    """DVPA calibration: §2.3 decision statistic on the hybrid split.

    Mirrors --stage ctccal's discipline (same split, same negative pool,
    same target-FPR raw-quantile rule, spotter-mechanism sanity gate) but
    scores with the DVPA length-adjusted statistic s_i = best-path CTC
    log-confidence - log(k_i) (Lin et al., Proc. Interspeech 2025, §2.3:
    confidence threshold = k_i * tau) instead of the CTC-WS per-char mean.

    blank_id is taken from the ctccal artifact (single source of truth;
    its decode-CER blank scan already verified coherence).

    Args:
        args: Parsed CLI args (``--force`` rescores the hybrid split).

    Returns:
        Exit code 0.

    Raises:
        RuntimeError: On missing ctccal artifact, hybrid class-length
            mismatch, or a broken spotter mechanism (mean per-row
            spoken-vs-random control AUC < 0.65 on the DVPA statistic,
            same probe-verified gate as ctccal).
    """
    import re

    if not ws2.CTC_HYB_PATH.exists():
        raise RuntimeError(
            "run --stage ctccal first (dvpa reuses its blank_id + sanity)")
    blank_id = int(v2.load_json(ws2.CTC_HYB_PATH)["blank_id"])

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

    # sanity (mechanism control): base-transcript words (spoken) must
    # out-score random pool words (absent) WITHIN each utterance on the
    # DVPA statistic -- same probe-verified design as stage_ctccal sanity
    # 2 (per-row statistic; ALL transcript words len>=2; gate 0.65).
    refs = [str(ctx["cal_items"][i].get("text", "")) for i in idx[:40]]
    ctrl_aucs: list = []
    pool_words = sorted(set(ctx["vocab"]["core"]))
    rng = np.random.default_rng(0)
    for wav, ref in zip(cal_waves[:40], refs):
        spoken = [w for w in re.findall(r"[a-z']{2,}", ref.lower())][:8]
        if not spoken:
            continue
        sset = set(spoken)
        rnd = [w for w in rng.choice(pool_words, size=8, replace=False)
               if w not in sset]
        if not rnd:
            continue
        stat = _dvpa_stat_one(model, processor, device, wav, spoken + rnd,
                              blank_id)
        ctrl_aucs.append(float(pp.auc_score(
            stat, np.array([1] * len(spoken) + [0] * len(rnd)))))
    auc_ctrl = float(np.mean(ctrl_aucs)) if ctrl_aucs else 0.5
    if ctrl_aucs:
        log(f"dvpa sanity: spoken-vs-random per-row control AUC={auc_ctrl:.4f}"
            f" (rows={len(ctrl_aucs)}; min={min(ctrl_aucs):.3f})")
    else:
        log("dvpa sanity: WARNING no control rows; skipping spoken-vs-"
            "random gate")
    if len(ctrl_aucs) < 5:
        log("dvpa sanity: WARNING control rows < 5; skipping spoken-vs-"
            "random gate")
    elif auc_ctrl < 0.65:
        raise RuntimeError(
            f"DVPA spotter mechanism sanity failed: mean per-row "
            f"spoken-vs-random control AUC={auc_ctrl:.4f} < 0.65 "
            f"(blank_id={blank_id})")

    # sanity 2 (RECORDED, not gated): pooled query-vs-distractor AUC on
    # the DVPA statistic -- the honest weakness probe (same convention as
    # ctccal: off-the-shelf base-960h alignment scores are weak on this
    # benchmark; the threshold is FPR-controlled regardless).
    sanity_rows = []
    for wav, words in zip(cal_waves[:40], cand_words[:40]):
        sanity_rows.append(_dvpa_stat_one(model, processor, device, wav,
                                          words, blank_id))
    s_san, l_san = _hybrid_rows_labels(sanity_rows, classes[:40])
    auc_san = float(pp.auc_score(s_san, l_san))
    log(f"dvpa sanity: pooled query-vs-distractor AUC={auc_san:.4f} "
        "(recorded; weak signal expected, threshold is FPR-controlled)")

    # full hybrid scoring (cached; resumable)
    cache = _ws2_cache_path("dvpa_hybrid_scores.json")
    if cache.exists() and not args.force:
        blob = v2.load_json(cache)
        rows = [np.asarray(r, dtype=np.float64) for r in blob["rows"]]
        if len(rows) != len(cand_words):
            raise RuntimeError("dvpa hybrid cache length mismatch; --force")
        if int(blob.get("blank_id", blank_id)) != blank_id:
            raise RuntimeError("dvpa hybrid cache blank_id mismatch; --force")
    else:
        rows = []
        for wav, words in zip(cal_waves, cand_words):
            rows.append(_dvpa_stat_one(model, processor, device, wav, words,
                                       blank_id))
        v2.save_json(cache, {"rows": [[float(v) for v in r] for r in rows],
                             "blank_id": blank_id})
        log(f"dvpa hybrid scores cached -> {cache}")

    s_word, lab_word = _hybrid_rows_labels(rows, classes)
    # deployment threshold: SAME negative pool + raw-quantile rule as the
    # CAR word gate / ctc_ws_gate (condition alignment: same split, same
    # negatives, same target FPR; only the decision statistic differs).
    # Paper-space equivalence: fire iff P(path) > k_i * tau  <=>
    # s_i = logconf_i - log(k_i) > log(tau) (dyn_vocab.py §2.3 section).
    neg = _negative_pool(s_word, lab_word)
    log_tau = dvpa.dvpa_calibrate_log_tau(neg, v2.DEPLOY_FPR)
    log_tau05 = dvpa.dvpa_calibrate_log_tau(neg, 0.05)
    tau_deploy = float(np.exp(log_tau)) if log_tau > -700.0 else 0.0
    fit = rpe.fit_calibration(s_word, lab_word, list(args.target_fprs))
    metrics = v2._gate_summary(s_word, lab_word, fit, tuple(args.target_fprs),
                               v2._reliability_bins(fit["calibrator_iso"],
                                                    s_word, lab_word))
    out = {
        "model": ws2.CTC_MODEL_DIRNAME, "blank_id": int(blank_id),
        "mechanism": ("DVPA confidence-activated decoding (Lin et al., "
                      "Proc. Interspeech 2025, §2.3); frozen-backbone "
                      "adaptation -- see docs/DVPA_ARM_NOTES.md"),
        "statistic": ("best-path CTC log-confidence - log(k_i) "
                      "(§2.3 k_i*threshold in log space)"),
        "sanity_auc": round(auc_san, 4),
        "control_auc_per_row": round(auc_ctrl, 4),
        "control_rows": int(len(ctrl_aucs)),
        "log_tau_deploy_fpr": round(log_tau, 6),
        "log_tau_005": round(log_tau05, 6),
        "tau_deploy_fpr": round(tau_deploy, 10),
        "n_negatives": int(len(neg)),
        "length_scaling": "k_i (paper §2.3), not per-char mean norm",
        "metrics": {k: v for k, v in metrics.items() if k != "reliability"},
        "metrics_reliability": metrics.get("reliability"),
    }
    ws2.DVPA_HYB_PATH.parent.mkdir(parents=True, exist_ok=True)
    v2.save_json(ws2.DVPA_HYB_PATH, out)
    log(f"dvpa hybrid calibrated: log_tau={log_tau:.4f} AUC={metrics['auc']} "
        f"FPR@95TPR={metrics['fpr_at_95tpr']} -> {ws2.DVPA_HYB_PATH}")
    return 0


def stage_dvpa_e2e(args: argparse.Namespace) -> int:
    """Run the dvpa_conf_gate arm over --n-sweep for ONE seed.

    Mirrors stage_s21's discipline (single seed per process,
    parallel-safe, merged into the same seed-scoped ws2 results file;
    ADDITIVE -- does not re-run or alter the lm/ctc arm blocks).

    Args:
        args: Parsed CLI args (seeds must be a single seed).

    Returns:
        Exit code 0.

    Raises:
        RuntimeError: On multiple seeds or missing dvpa calibration
            artifact.
    """
    if len(args.seeds) != 1:
        raise RuntimeError(
            "stage dvpa_e2e runs one seed per process (parallel-safe); got "
            f"{args.seeds}")
    seed = args.seeds[0]
    if not ws2.DVPA_HYB_PATH.exists():
        raise RuntimeError("run --stage dvpa first")
    dvpa_blob = v2.load_json(ws2.DVPA_HYB_PATH)
    log_tau = float(dvpa_blob["log_tau_deploy_fpr"])
    blank_id = int(dvpa_blob["blank_id"])

    ctx = v2.build_ctx(args, need_model=False, need_asr=True)
    ctx["alpha_gate"] = v2.ALPHA_GATE_DEFAULT
    device = ctx["device"]
    path = _results_path(seed)
    for n_bias in args.n_sweep:
        blocks = _run_dvpa_arm(seed, n_bias, ctx, log_tau, device, blank_id)
        _merge_results(path, seed, n_bias, blocks,
                       {"dvpa_log_tau": log_tau, "dvpa_blank_id": blank_id,
                        "dvpa_mechanism": ("Lin et al. IS 2025 §2.3 "
                                           "confidence-activated decoding "
                                           "(frozen-backbone adaptation)")})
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
                        choices=("lm", "beta", "ctccal", "s21", "dvpa",
                                 "dvpa_e2e", "analyze"))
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
    "dvpa": stage_dvpa,
    "dvpa_e2e": stage_dvpa_e2e,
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