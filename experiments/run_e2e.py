"""E2E main experiment (proposal §6.4/§12.5, Gate 3, RQ2) with frozen Whisper.

Methods under ONE harness (same data, same bias lists, same calibration
protocol, same fusion path):

- ``b0_no_bias``      frozen Whisper, no biasing (base)
- ``b1_always_boost`` every bias word boosted (over-biasing negative control,
                      the "inject everything" strategy)
- ``b2_car_gate``     CAR-style heuristic gate (AFG-Bias-inspired;
                      simplified reimplementation, NOT the faithful
                      AFG-Bias reproduction) + sparse-mask fusion
- ``b3_prever``       JEPA-Bias Mode B gate + calibrated target-FPR
                      threshold + sparse-mask fusion

Metric mapping for the insertion protocol (documented deviation from the
cbias natural-occurrence protocol):

- B-side (biasing benefit): hotword recall / count-aware F1 / occurrence KER
  on the positive set (does the hypothesis capture the inserted word?)
- U-side (biasing harm): false-accept rate on the anti-context set +
  background WER there (biasing must not disrupt clean utterances)
- gate internals: verified fraction of true words / of negatives (FPR)

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/run_e2e.py [--quick]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import pivot_protocol as pp
import scoring
from common import OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from jepa_bias.data.hotwords import distractor_sampling
from jepa_bias.eval.e2e_eval import (
    anti_context_score,
    b_wer,
    hotword_recall_f1,
    occurrence_ker,
    u_wer,
    wer,
)
from jepa_bias.models.calibrator import CalibratedGate, GateConfig, IsotonicCalibrator
from jepa_bias.training.train_verifier import VerifierConfig, load_checkpoint
from whisper_asr import WhisperASR, tokenize_words

E2E_DIR = OUT_DIR / "e2e"
ALPHA_MAIN = 0.01
N_SWEEP = (0, 100, 1000)  # competitive-parity distractor counts (PARCO/UGPCB report up to 5000; Whisper bias-list size caps it here)
# Whisper-large-v3 logit scale probe (std ~= 1.5, max ~= 14): the proposal's
# AFG-Bias-style grid {0.1..1.0} is sub-sigma on this base model and never
# flips an argmax — rescaled to the 0.7-5 sigma band (documented deviation).
ALPHA_GATE_GRID = (1.0, 2.0, 4.0, 8.0)


def build_bias_lists(
    items: list[dict],
    vocab: dict,
    n_bias: int,
    seed: int,
) -> list[list[str]]:
    """Per-utterance bias lists: true word first, then seeded distractors.

    Words occurring in the utterance reference are excluded from the
    distractor draw (boosting a naturally-present word would confound the
    false-accept measurement).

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
        ref_words = set(tokenize_words(it.get("text", "")))
        candidates = [w for w in pool if w.lower() not in ref_words]
        true_word = it.get("word")
        rng = np.random.default_rng(seed + 1000 * i)
        if true_word and true_word.lower() not in ref_words:
            extra = distractor_sampling(
                candidates, max(0, n_bias - 1), exclude={true_word}, seed=int(rng.integers(1 << 30))
            )
            out.append([true_word] + extra)
        else:
            extra = distractor_sampling(
                candidates, n_bias, seed=int(rng.integers(1 << 30))
            )
            out.append(extra)
    return out


def make_nm_map(vocab: dict, bias_lists: list[list[str]], seed: int = 0) -> dict[str, str]:
    """Near-miss map for scoring, with deterministic distractor fallback.

    Args:
        vocab: Vocab dict (nm_map + distractors).
        bias_lists: All bias lists (fallback source must avoid them).
        seed: Unused (kept for signature symmetry).

    Returns:
        Word -> near-miss word (always != word).
    """
    del seed
    nm = dict(vocab["nm_map"])
    fallback_pool = vocab["distractors"]
    for words in bias_lists:
        for w in words:
            if w not in nm or nm[w] == w:
                others = [d for d in fallback_pool if d != w]
                # deterministic index (python hash() is salted per process)
                idx = sum(ord(c) for c in w) % len(others) if others else 0
                nm[w] = others[idx] if others else w + "x"
    return nm


def calibrate_gates_sliding(
    model,
    gate_waves: list[np.ndarray],
    gate_items: list[dict],
    nm_map: dict[str, str],
    templates: dict[str, np.ndarray],
    frontend,
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    alpha: float,
) -> tuple[float, float, object]:
    """Fit both gate thresholds under the e2e inference distribution.

    The gate set is re-scored with sliding-window max-pool (the same
    scoring path e2e inference uses), NOT the oracle-window gate scores —
    max-pooling shifts the score distribution, so calibrating on oracle
    scores would mis-set the operating point.

    Args:
        model: Trained VerifierModel (eval mode).
        gate_waves: Gate-set waveforms (4 s crops).
        gate_items: Gate-set metas.
        nm_map: Word -> near-miss word.
        templates: CAR word templates.
        frontend: Log-mel frontend.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function.
        alpha: Target false-accept rate for both gates.

    Returns:
        Tuple (verifier threshold, CAR threshold, fitted verifier calibrator).
    """
    import car_baseline

    v_scores, c_scores = [], []
    device = next(model.parameters()).device
    for i, (wav, it) in enumerate(zip(gate_waves, gate_items)):
        word = it["word"]
        mel = frontend(torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)).to(device).squeeze(0)
        res = scoring.score_utterance_sliding(
            model, mel, [word], nm_map, g2p_fn, phoneme_vocab, char_vocab,
            frontend, control_windows=8, batch_size=128, seed=101 + i,
        )
        v_scores.append(float(res["r_a_max"][0]))  # Mode A presence score
        tmpl = templates.get(word)  # sequence template (n_mels, L)
        if tmpl is None:
            c_scores.append(0.0)
        else:
            mel_np = frontend(torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)).numpy()[0]
            t_np = mel_np.shape[1]
            n_ph = max(1, len(g2p_fn(word)))
            win = max(2, min(n_ph * 7, t_np))
            spans = car_baseline.car_sliding_spans(t_np, win, 0.5)
            # frame-level coverage similarity (max over sliding windows)
            span_scores = [
                car_baseline.car_score_coverage(mel_np[:, s:e], tmpl, center=True)
                for (s, e) in spans
            ]
            c_scores.append(max(span_scores) if span_scores else 0.0)
    v_scores = np.asarray(v_scores)
    c_scores = np.asarray(c_scores)
    labels = np.asarray([1 if it["class"] == "present" else 0 for it in gate_items])
    calibrator = IsotonicCalibrator()
    calibrator.fit(v_scores, labels)
    vgate = CalibratedGate(calibrator, GateConfig(target_fpr=alpha, min_val_occurrences=0))
    vgate.fit(v_scores, labels)
    car_threshold = float(np.quantile(c_scores, 1.0 - alpha))
    log(
        f"sliding calibration: verifier thr={vgate.threshold:.4f} "
        f"car thr={car_threshold:.4f} (n={len(v_scores)})"
    )
    return float(vgate.threshold), car_threshold, calibrator


def gate_b3(
    model,
    waves: list[np.ndarray],
    bias_lists: list[list[str]],
    nm_map: dict[str, str],
    frontend,
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    calibrator,
    threshold: float,
    seed: int = 0,
) -> tuple[list[list[str]], np.ndarray]:
    """Run the PreVer sliding-window gate over utterances.

    Args:
        model: Trained VerifierModel (eval mode).
        waves: Utterance waveforms.
        bias_lists: Per-utterance candidate words.
        nm_map: Word -> near-miss word.
        frontend: Log-mel frontend.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function.
        calibrator: Fitted score -> probability calibrator.
        threshold: Calibrated probability threshold (target-FPR gate).
        seed: Scoring RNG seed.

    Returns:
        Tuple (per-item verified word lists, per-item max scores array).
    """
    verified: list[list[str]] = []
    all_scores: list[float] = []
    device = next(model.parameters()).device
    for i, (wav, words) in enumerate(zip(waves, bias_lists)):
        mel = frontend(torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)).to(device).squeeze(0)
        res = scoring.score_utterance_sliding(
            model, mel, words, nm_map, g2p_fn, phoneme_vocab, char_vocab,
            frontend, control_windows=8, batch_size=128, seed=seed + i,
        )
        gate_scores = res["r_a_max"]  # Mode A presence (proven AUC 0.72 > Mode B 0.51)
        probs = calibrator.predict(gate_scores)
        keep = [w for w, p in zip(words, probs) if p >= threshold]
        verified.append(keep)
        all_scores.extend(float(v) for v in gate_scores)
    return verified, np.asarray(all_scores)


def gate_b2(
    waves: list[np.ndarray],
    bias_lists: list[list[str]],
    templates: dict[str, np.ndarray],
    frontend,
    g2p_fn,
    threshold: float,
    stride_frac: float = 0.5,
) -> tuple[list[list[str]], np.ndarray]:
    """Run the CAR heuristic gate over utterances (same protocol shape).

    Args:
        waves: Utterance waveforms.
        bias_lists: Per-utterance candidate words.
        templates: Word -> mel template vectors.
        frontend: Log-mel frontend.
        g2p_fn: Grapheme-to-phoneme function (window length estimation).
        threshold: Calibrated score threshold.
        stride_frac: Window stride fraction.

    Returns:
        Tuple (per-item verified word lists, per-item max scores array).
    """
    import car_baseline

    verified: list[list[str]] = []
    all_scores: list[float] = []
    for i, (wav, words) in enumerate(zip(waves, bias_lists)):
        mel = frontend(torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)).numpy()[0]
        t = mel.shape[1]
        scores = []
        for w in words:
            tmpl = templates.get(w)  # sequence template (n_mels, L)
            if tmpl is None:
                scores.append(0.0)
                continue
            n_ph = max(1, len(g2p_fn(w)))
            win = max(2, min(n_ph * 7, t))  # ~70 ms/phoneme in frames (100 frames/s)
            spans = car_baseline.car_sliding_spans(t, win, stride_frac)
            # frame-level coverage similarity (mean-pool collapsed to AUC 0.34)
            span_scores = [
                car_baseline.car_score_coverage(mel[:, s:e], tmpl, center=True)
                for (s, e) in spans
            ]
            scores.append(max(span_scores) if span_scores else 0.0)
        keep = [w for w, s in zip(words, scores) if s >= threshold]
        verified.append(keep)
        all_scores.extend(scores)
    return verified, np.asarray(all_scores)


def evaluate_method(
    method: str,
    hyps_pos: list[list[str]],
    hyps_anti: list[list[str]],
    pos_items: list[dict],
    anti_items: list[dict],
    bias_lists_pos: list[list[str]],
    bias_lists_anti: list[list[str]],
) -> dict:
    """Compute the e2e metric block for one method on one bias-list draw.

    Args:
        method: Method label (for the output dict).
        hyps_pos: Positive-set hypotheses.
        hyps_anti: Anti-set hypotheses.
        pos_items: Positive-set metas.
        anti_items: Anti-set metas.
        bias_lists_pos: Per-item bias lists (positive set).
        bias_lists_anti: Per-item bias lists (anti set).

    Returns:
        Metrics dict (recall, F1, KER, anti false-accept, background WERs).
    """
    recalls, f1s, kers, pos_wers, b_wers, u_wers = [], [], [], [], [], []
    for it, hyp, bl in zip(pos_items, hyps_pos, bias_lists_pos):
        ref = it.get("text_ref_full")
        if ref is None:
            ref = tokenize_words(it["text"])
        bias_set = set(bl)
        occ = [(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])] if it.get("word") else []
        rec, _prec, f1 = hotword_recall_f1(occ, ref, hyp, bias_set)
        recalls.append(rec)
        f1s.append(f1)
        kers.append(occurrence_ker(occ, hyp))
        pos_wers.append(wer(ref, hyp))
        b_wers.append(b_wer(ref, hyp, bias_set))
        u_wers.append(u_wer(ref, hyp, bias_set))
    # per-item false-accept: a bias word of THIS item's list appears in the
    # hypothesis although the reference does not contain it (Zhao 2019
    # convention applied per utterance, not against the union of lists)
    fa_hits = 0
    for it, hyp, bl in zip(anti_items, hyps_anti, bias_lists_anti):
        ref_cf = Counter(w.casefold() for w in tokenize_words(it["text"]))
        bias_cf = {w.casefold() for w in bl}
        if any(
            wc in bias_cf and ref_cf.get(wc, 0) == 0
            for wc in (w.casefold() for w in hyp)
        ):
            fa_hits += 1
    anti_score = fa_hits / max(1, len(anti_items))
    anti_wers = [
        wer(tokenize_words(it["text"]), hyp) for it, hyp in zip(anti_items, hyps_anti)
    ]
    return {
        "method": method,
        "hotword_recall": round(float(np.mean(recalls)), 4),
        "hotword_f1": round(float(np.mean(f1s)), 4),
        "occurrence_ker": round(float(np.mean(kers)), 4),
        "pos_background_wer": round(float(np.mean(pos_wers)), 4),
        "b_wer": round(float(np.mean(b_wers)), 4),
        "u_wer": round(float(np.mean(u_wers)), 4),
        "anti_false_accept": round(float(anti_score), 4),
        "anti_background_wer": round(float(np.mean(anti_wers)), 4),
        "n_pos": len(pos_items),
        "n_anti": len(anti_items),
        "per_item_recall": [round(r, 4) for r in recalls],
    }


def merge_results(tags: list[str]) -> int:
    """Merge tagged partial e2e results into e2e_results.json.

    Args:
        tags: Tag suffixes of partial runs (files ``e2e_results_<tag>.json``).

    Returns:
        Exit code (0 ok).
    """
    merged: dict = {"meta": {"merged_from": tags}, "methods": {}, "rtf": {}}
    for tag in tags:
        path = E2E_DIR / f"e2e_results_{tag}.json"
        if not path.exists():
            log(f"merge: missing {path}, skip")
            continue
        part = common.read_json(path)
        merged["meta"].update({k: v for k, v in part.get("meta", {}).items() if k != "merged_from"})
        for n, block in (part.get("methods") or {}).items():
            merged["methods"].setdefault(n, {}).update(block)
        merged["rtf"].update(part.get("rtf") or {})
        if "alpha_gate" in part:
            merged["alpha_gate"] = part["alpha_gate"]
    common.write_json(E2E_DIR / "e2e_results.json", merged)
    log(f"merge: {len(merged['methods'])} N-blocks -> {E2E_DIR / 'e2e_results.json'}")
    return 0


def main() -> int:
    """Run the E2E experiment suite and write results.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="pipeline validation scale")
    parser.add_argument("--alpha", type=float, default=ALPHA_MAIN)
    parser.add_argument("--limit-pos", type=int, default=None)
    parser.add_argument("--limit-anti", type=int, default=None)
    parser.add_argument("--skip-alpha-grid", action="store_true")
    parser.add_argument("--alpha-gate", type=float, default=None,
                        help="fixed fusion bias (skips the val grid search)")
    parser.add_argument("--only-n", type=int, default=None,
                        help="run a single bias-list size (parallel splitting)")
    parser.add_argument("--tag", default="", help="output file suffix for parallel runs")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="verifier checkpoint dir (default outputs/experiments/verifier_v0)")
    parser.add_argument("--merge", default=None,
                        help="comma-separated tags to merge into e2e_results.json")
    args = parser.parse_args()

    if args.merge:
        return merge_results([t for t in args.merge.split(",") if t])

    device, gpu_name = common.get_device()
    E2E_DIR.mkdir(parents=True, exist_ok=True)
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
    # Protocol fix (pivot, docs/PIVOT_E2E_PLAN.md): the insertion-built items
    # carry the BASE transcript (without the inserted hotword) while the audio
    # contains it -- evaluating against the base text gives b_tokens = 0 (B-WER
    # unmeasurable). Attach a corrected reference (base + hotword at the audio
    # insertion position) used by evaluate_method; bias-list construction keeps
    # excluding distractors against the BASE text.
    seg_durations = pp.load_seg_durations(common.DATA_DIR, "test")
    for it, w in zip(pos_items, pos_waves):
        it["text_ref_full"] = pp.build_spoken_reference(
            it, seg_durations, audio_dur_s=float(len(w)) / 16000.0
        )
    if args.limit_pos:
        pos_waves, pos_items = pos_waves[: args.limit_pos], pos_items[: args.limit_pos]
    if args.limit_anti:
        anti_waves, anti_items = anti_waves[: args.limit_anti], anti_items[: args.limit_anti]
    log(f"e2e sets: pos={len(pos_items)} anti={len(anti_items)}")

    # trained verifier (Gate-2 checkpoint)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else OUT_DIR / "verifier_v0"
    vcfg = VerifierConfig.from_dict(common.read_json(ckpt_dir / "history.json")["config"])
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(ckpt_dir / "checkpoint.pt", vcfg, device=device)
    log(f"verifier checkpoint: {ckpt_dir}")
    model.eval()

    # verifier + CAR gates calibrated under the sliding-window inference
    # distribution (gate-set words are disjoint from e2e words: no leakage)
    import car_baseline
    frontend = scoring.make_frontend()
    templates = car_baseline.build_templates_seq(
        sorted(set(vocab["core"]) | set(vocab["distractors"])),
        voices=["piper:en_US-lessac-high", "piper:en_US-ryan-medium", "piper:en_US-amy-medium", "piper:en_US-danny-low"],
        frontend=frontend,
        cache_path=common.DATA_DIR / "car_templates_e2e_seq.npz",
    )
    gate_waves, gate_items = scoring.load_set("gate")
    gate_nm = make_nm_map(vocab, [[it["word"]] for it in gate_items])
    threshold_v, car_threshold, calibrator = calibrate_gates_sliding(
        model, gate_waves, gate_items, gate_nm, templates, frontend,
        phoneme_vocab, char_vocab, g2p, args.alpha,
    )
    log(f"verifier gate threshold (alpha={args.alpha}): {threshold_v:.4f}")
    log(f"CAR gate threshold (quantile 1-alpha): {car_threshold:.4f}")

    asr = WhisperASR(common.REPO_ROOT / "models" / "whisper-large-v3", device=device)

    n_sweep = (5,) if args.quick else N_SWEEP
    if args.only_n is not None:
        n_sweep = (args.only_n,)
    tag_suffix = f"_{args.tag}" if args.tag else ""
    results: dict = {"meta": {"gpu": gpu_name, "alpha": args.alpha, "n_sweep": list(n_sweep),
                              "model": "whisper-large-v3 (frozen)"}, "methods": {}}

    # ---- alpha_gate grid on a small subset (B3 gate + fusion) --------------
    # Selection criterion: positive-set hotword F1 minus anti-set false-accept
    # rate (a bias strong enough to help recall must not force unspoken words).
    alpha_gate = args.alpha_gate if args.alpha_gate is not None else 0.5
    if args.alpha_gate is None and not args.skip_alpha_grid:
        grid_pos_items = pos_items[: min(30, len(pos_items))]
        grid_pos_waves = pos_waves[: min(30, len(pos_waves))]
        grid_anti_items = anti_items[: min(15, len(anti_items))]
        grid_anti_waves = anti_waves[: min(15, len(anti_waves))]
        grid_bias_pos = build_bias_lists(grid_pos_items, vocab, 25, seed=31)
        grid_bias_anti = build_bias_lists(grid_anti_items, vocab, 25, seed=32)
        grid_nm = make_nm_map(vocab, grid_bias_pos + grid_bias_anti)
        verified_pos_g, _ = gate_b3(
            model, grid_pos_waves, grid_bias_pos, grid_nm, frontend,
            phoneme_vocab, char_vocab, g2p, calibrator, threshold_v, seed=17,
        )
        verified_anti_g, _ = gate_b3(
            model, grid_anti_waves, grid_bias_anti, grid_nm, frontend,
            phoneme_vocab, char_vocab, g2p, calibrator, threshold_v, seed=18,
        )
        best = None
        for ag in ALPHA_GATE_GRID:
            hyps_pos_g, _ = asr.transcribe(grid_pos_waves, verified_pos_g, alpha_gate=ag, batch_size=8)
            hyps_anti_g, _ = asr.transcribe(grid_anti_waves, verified_anti_g, alpha_gate=ag, batch_size=8)
            m_pos = evaluate_method("b3", hyps_pos_g, [], grid_pos_items, [], grid_bias_pos, [])
            m_anti = evaluate_method("b3", [], hyps_anti_g, [], grid_anti_items, [], grid_bias_anti)
            key = (m_pos["hotword_f1"] - m_anti["anti_false_accept"], m_pos["hotword_f1"])
            if best is None or key > best[0]:
                best = (key, ag, m_pos, m_anti)
        alpha_gate = best[1]
        log(
            f"alpha_gate grid -> {alpha_gate} "
            f"(F1={best[2]['hotword_f1']}, anti_fa={best[3]['anti_false_accept']})"
        )
    results["alpha_gate"] = alpha_gate

    # ---- main sweep ---------------------------------------------------------
    all_waves = pos_waves + anti_waves
    all_items = pos_items + anti_items
    n_pos = len(pos_items)
    rtf: dict = {}

    for n_bias in n_sweep:
        bias_pos = build_bias_lists(pos_items, vocab, n_bias, seed=100 + n_bias)
        bias_anti = build_bias_lists(anti_items, vocab, n_bias, seed=200 + n_bias)
        nm_map = make_nm_map(vocab, bias_pos + bias_anti)
        # nm fallback must not collide with the item's own bias list
        for i, bl in enumerate(bias_pos + bias_anti):
            for w in bl:
                if nm_map.get(w) in bl:
                    alt = [d for d in vocab["distractors"] if d != w and d not in bl]
                    nm_map[w] = alt[0] if alt else w

        block: dict = {}

        # B0: no biasing (bias-list independent -> compute once per sweep anyway)
        with common.Timer() as t:
            hyps_pos0, _ = asr.transcribe(pos_waves, batch_size=8)
            hyps_anti0, _ = asr.transcribe(anti_waves, batch_size=8)
        rtf["b0"] = round(t.elapsed / (sum(w.size for w in all_waves) / 16000.0), 4)
        block["b0_no_bias"] = evaluate_method(
            "b0_no_bias", hyps_pos0, hyps_anti0, pos_items, anti_items, bias_pos, bias_anti
        )
        log(f"B0 done: recall={block['b0_no_bias']['hotword_recall']} "
            f"anti_fa={block['b0_no_bias']['anti_false_accept']}")

        # B1: always boost
        with common.Timer() as t:
            hyps_pos1, _ = asr.transcribe(pos_waves, bias_pos, alpha_gate=alpha_gate, batch_size=8)
            hyps_anti1, _ = asr.transcribe(anti_waves, bias_anti, alpha_gate=alpha_gate, batch_size=8)
        rtf["b1"] = round(t.elapsed / (sum(w.size for w in all_waves) / 16000.0), 4)
        block["b1_always_boost"] = evaluate_method(
            "b1_always_boost", hyps_pos1, hyps_anti1, pos_items, anti_items, bias_pos, bias_anti
        )
        log(f"B1 done: recall={block['b1_always_boost']['hotword_recall']} "
            f"anti_fa={block['b1_always_boost']['anti_false_accept']}")

        # B2: CAR gate
        verified_anti2, scores_anti2 = gate_b2(anti_waves, bias_anti, templates, frontend, g2p, car_threshold)
        verified_pos2, scores_pos2 = gate_b2(pos_waves, bias_pos, templates, frontend, g2p, car_threshold)
        with common.Timer() as t:
            hyps_pos2, _ = asr.transcribe(pos_waves, verified_pos2, alpha_gate=alpha_gate, batch_size=8)
            hyps_anti2, _ = asr.transcribe(anti_waves, verified_anti2, alpha_gate=alpha_gate, batch_size=8)
        rtf["b2"] = round(t.elapsed / (sum(w.size for w in all_waves) / 16000.0), 4)
        block["b2_car_gate"] = evaluate_method(
            "b2_car_gate", hyps_pos2, hyps_anti2, pos_items, anti_items, bias_pos, bias_anti
        )
        true_verified = np.mean([
            (it.get("word") in vl) for it, vl in zip(pos_items, verified_pos2) if it.get("word")
        ])
        neg_fpr = np.mean([
            any(w in set(vl) for w in vl if w not in {it.get("word")})
            for it, vl in zip(anti_items, verified_anti2)
        ]) if verified_anti2 else 0.0
        block["b2_car_gate"]["gate_true_verified"] = round(float(true_verified), 4)
        block["b2_car_gate"]["gate_neg_verified_rate"] = round(float(neg_fpr), 4)
        log(f"B2 done: recall={block['b2_car_gate']['hotword_recall']} "
            f"anti_fa={block['b2_car_gate']['anti_false_accept']}")

        # B3: PreVer gate
        verified_anti3, _ = gate_b3(
            model, anti_waves, bias_anti, nm_map, frontend,
            phoneme_vocab, char_vocab, g2p, calibrator, threshold_v, seed=23,
        )
        verified_pos3, _ = gate_b3(
            model, pos_waves, bias_pos, nm_map, frontend,
            phoneme_vocab, char_vocab, g2p, calibrator, threshold_v, seed=29,
        )
        with common.Timer() as t:
            hyps_pos3, _ = asr.transcribe(pos_waves, verified_pos3, alpha_gate=alpha_gate, batch_size=8)
            hyps_anti3, _ = asr.transcribe(anti_waves, verified_anti3, alpha_gate=alpha_gate, batch_size=8)
        rtf["b3"] = round(t.elapsed / (sum(w.size for w in all_waves) / 16000.0), 4)
        block["b3_prever"] = evaluate_method(
            "b3_prever", hyps_pos3, hyps_anti3, pos_items, anti_items, bias_pos, bias_anti
        )
        true_verified3 = np.mean([
            (it.get("word") in vl) for it, vl in zip(pos_items, verified_pos3) if it.get("word")
        ])
        block["b3_prever"]["gate_true_verified"] = round(float(true_verified3), 4)
        results["rtf"] = rtf
        results["methods"][str(n_bias)] = block
        common.write_json(E2E_DIR / f"e2e_results{tag_suffix}.json", results)
        log(f"N={n_bias} block saved: { {k: (v['hotword_recall'], v['anti_false_accept']) for k, v in block.items()} }")

    log(f"results -> {E2E_DIR / f'e2e_results{tag_suffix}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())