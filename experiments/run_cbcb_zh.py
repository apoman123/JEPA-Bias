"""CBCB (Yang et al., Interspeech 2024, yang24j) faithful-baseline runner.

ZH track: frozen FireRedASR-LLM-L on the inserted_zh AISHELL-1 harness
(same sets / bias-list protocol / metrics / seeds as
``run_afgbias_firered.py --stage eval``'s harness arm).  Method core
(confidence-CV homophone detector, CV filter, cascaded structure) lives in
``experiments/cbcb_arms.py`` with per-decision paper citations.

Arms (keys frozen per repo convention; display names in
``cbcb_arms.CBCC_DISPLAY_NAMES``):

- ``cbcb``          paper's CBCB row structure: unbiased frozen-backbone
                    decode WITH per-token confidence (exp(log softmax),
                    Eq. 2) -> CBCB detection/correction against the item's
                    bias list as the context list tcp (Eq. 3).  The paper's
                    trained syllable bias model (§3.2) is NOT reimplemented
                    (deviation #1 in cbcb_arms docstring; Table 4 bounds its
                    contribution: swapping it for a general bias model moves
                    Test-Aishell1-Large B-CER 6.77 -> 7.14, ~5% relative,
                    while removing the homophone detector moves B-CER
                    6.77 -> 10.84 -- the detector is the dominant component
                    and IS faithful here).
- ``cbcb_cascade``  paper's SF+CBCB row structure (§4.3, Table 2): bias
                    decode via ``HotwordBoostProcessor`` (uniform logits
                    boost over bias-list subword ids -- the harness's
                    shallow-fusion mechanism family, same as
                    whisper_asr.HotwordBiasProcessor) then the SAME
                    detection/correction on the boosted decode.  The paper's
                    base is WFST shallow fusion with context-graph score
                    6.0 (§4.2); a WFST graph score is not transferable to
                    Qwen2 logits, so the boost magnitude is a harness-side
                    hyperparameter (``--cascade-alpha``, default 1.0; the
                    repo's FireRed-side AFG alpha is 0.4, its Whisper-side
                    alpha_gate is 4.0 -- grid {0.4, 1.0, 2.0, 4.0} if the
                    parent wants a sweep).  Deviation #2.

EN applicability: CBCB is Mandarin-specific (pinyin homophones, tone-aware
Eq. 5 alpha, syllable bias model) and validated on Mandarin only (§5 lists
other languages as future work).  An EN arm would need re-derived SIMth /
alpha on CMU phonemes with no paper calibration -- an adaptation, not a
reproduction; NO EN arm is run (the language-agnostic core exists in
cbcb_arms.cbc_detect_and_correct via injectable g2p + tone_aware flag for a
future clearly-labeled adaptation).

Stages (one process per stage):

- ``smoke``    GPU sanity: decode 4 AISHELL-1 test wavs WITH confidence;
               verify (a) units == tokenize_zh(raw decoded text) per
               utterance (metric-boundary granularity contract), (b)
               confidences in (0, 1] and aligned 1:1 with units, (c) the
               boost processor decodes without error.  Fails loudly.
- ``eval``     inserted_zh e2e pos/anti, seeds x N sweep, both arms;
               unbiased decode cached once per set (bias-independent);
               cascade decode cached per (set, seed, N, alpha, rep).
               Results: outputs/experiments/cbcb_zh/cbcb_zh_results_s{seed}
               __cbcbzh.json (merge-safe per seed).
- ``analyze``  aggregate mean+-std over seeds per (N, arm); write
               cbcb_zh_summary.{json,md}; print the table.

Usage (server, GPU1; GPU0 belongs to another job -- never touch):
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/apoman/FireRedASR \
        .venv-gpu/bin/python experiments/run_cbcb_zh.py --stage smoke
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/apoman/FireRedASR \
        .venv-gpu/bin/python experiments/run_cbcb_zh.py --stage eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cbcb_arms
import run_afgbias_firered as R
import zh_lang
from afgbias_firered import FireRedBackbone
from common import DATA_DIR, OUT_DIR, log
from jepa_bias.eval.e2e_eval import edit_distance
from run_afgbias_firered import (MODEL_DIR, REP_PENALTY, TRAIN_SEEDS,
                                 build_bias_lists_zh_local, get_device,
                                 harness_items, load_wav)

OUT_ROOT = OUT_DIR / "cbcb_zh"
CACHE_DIR = OUT_ROOT / "cache"
SEEDS_DEFAULT = list(TRAIN_SEEDS)
N_SWEEP_DEFAULT = (0, 100, 500, 1000, 2000)
CASCADE_ALPHA_DEFAULT = 1.0  # harness-side (deviation #2; see docstring)
ARMS = ("cbcb", "cbcb_cascade")

# Phrase pinyin cache shared across utterances/configs (the bias pool
# repeats words across items; pypinyin is the detector's hot path).
_PY_CACHE: dict[str, list[str]] = {}


def cached_g2p(word: str) -> list[str]:
    """Memoized ``zh_lang.zh_g2p`` (one entry per distinct word)."""
    if word not in _PY_CACHE:
        _PY_CACHE[word] = zh_lang.zh_g2p(word)
    return _PY_CACHE[word]


def _results_path(seed: int) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    return OUT_ROOT / f"cbcb_zh_results_s{seed}__cbcbzh.json"


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# decode helpers (cached, confidence-aware)
# ---------------------------------------------------------------------------

def _decode_chunk(bb, waves: list, proc=None, rep_penalty: float = None,
                  return_text: bool = False) -> list:
    """Decode one chunk with confidence; chunking mirrors decode_batch."""
    return cbcb_arms.decode_waves_with_confidence(
        bb, waves, logits_processor=[proc] if proc is not None else None,
        repetition_penalty=(REP_PENALTY if rep_penalty is None
                            else rep_penalty),
        return_text=return_text)


def decode_set_cached(bb, waves: list, tag: str, batch: int,
                      rep_penalty: float,
                      bias_lists: list[list[str]] | None = None,
                      alpha: float | None = None) -> list:
    """Decode (or load cached) (units, confs) per utterance for one set.

    Chunking mirrors run_afgbias_firered.decode_batch (contiguous slices,
    shared prompt -> identical input_ids per chunk).  When ``bias_lists``
    and ``alpha`` are given (cascade arm), each chunk's utterances get a
    ``HotwordBoostProcessor`` built from that chunk's slice of the bias
    lists (uniform logits boost over bias-list subword ids -- the
    harness's shallow-fusion mechanism family).  The cache tag must
    identify every decode-affecting knob (set, arm, alpha, rep, seed, N).

    Args:
        bb: FireRedBackbone instance (frozen).
        waves: 16 kHz float32 waveforms (one per utterance).
        tag: Cache identity (file stem under CACHE_DIR).
        batch: Decoding batch size.
        rep_penalty: Decode repetition penalty (cached; mismatch -> error).
        bias_lists: Per-utterance bias lists (cascade arm only).
        alpha: Boost magnitude on hotword ids (cascade arm only).

    Returns:
        List of (unit list, confidence list) aligned with ``waves``.
    """
    # Decode-rev marker: rev1 caches (written before the 2026-12-26
    # gen-only-sequences fix in cbcb_arms.decode_waves_with_confidence)
    # contain mostly-empty unit lists -- the prompt_len slice dropped real
    # hypothesis tokens. The rev bump makes stale rev1 files inert without
    # requiring a manual rm under CACHE_DIR.
    path = CACHE_DIR / f"dec_{tag}_rev2_n{len(waves)}.json"
    if path.exists():
        blob = _load_json(path)
        if float(blob.get("rep_penalty", rep_penalty)) != float(rep_penalty):
            raise RuntimeError(f"decode cache rep_penalty mismatch: {path}")
        if len(blob["rows"]) != len(waves):
            raise RuntimeError(f"decode cache row count mismatch: {path}")
        return [(list(u), [float(c) for c in conf])
                for u, conf in blob["rows"]]
    rows = []
    t0 = time.time()
    for i0 in range(0, len(waves), batch):
        i1 = min(i0 + batch, len(waves))
        cw = [waves[i] for i in range(i0, i1)]
        proc = None
        if bias_lists is not None and alpha is not None:
            bias = cbcb_arms.build_boost_matrix(
                bb.tokenizer, bias_lists[i0:i1], alpha, bb.vocab_size)
            proc = cbcb_arms.HotwordBoostProcessor(bias.to(bb.device))
        rows.extend(_decode_chunk(bb, cw, proc, rep_penalty))
        log(f"[cbcb:{tag}] decoded {i1}/{len(waves)} "
            f"({time.time() - t0:.0f}s)")
    _save_json(path, {"rep_penalty": rep_penalty,
                      "rows": [[u, c] for u, c in rows]})
    return rows


# ---------------------------------------------------------------------------
# metrics (same boundary as run_afgbias_firered.eval_harness)
# ---------------------------------------------------------------------------

def _metric_block(recalls, f1s, precs, cers, b_cers, u_cers, antis,
                  overall_ed, overall_ref, det=None, per_item=None) -> dict:
    def _m(xs):
        return round(float(np.mean(xs)), 4) if xs else 0.0
    block = {
        "hotword_recall": _m(recalls),
        "hotword_f1": _m(f1s),
        "hotword_precision": _m(precs),
        "cer": _m(cers),
        # paper headline metrics (§4.3: CER -31.2%, B-CER -52%)
        "b_cer": _m(b_cers),
        "u_cer": _m(u_cers),
        "anti_false_accept": _m(antis),
        "overall_cer": round(overall_ed / max(1, overall_ref), 4),
    }
    if det is not None:
        block["det_items_with_replacement"] = det["items_with_repl"]
        block["det_mean_replacements"] = det["mean_repl"]
        block["det_mean_sn"] = det["mean_sn"]
    if per_item is not None:
        # additive per-item export (canonical-basis unification 2026-12-26):
        # same keys as run_afgbias_firered._harness_metrics per_item, so
        # downstream precision derivation / CPU replay is runner-agnostic.
        block["per_item"] = per_item
    return block


def _evaluate(hyps_pos, hyps_anti, pos_refs, pos_spans, pos_items,
              bias_pos, anti_refs, anti_items, bias_anti, det_logs=None):
    """Compute one arm's metric block on the corrected hypotheses."""
    import zh_lang as zl
    recalls, f1s, precs, cers, b_cers, u_cers = [], [], [], [], [], []
    pos_ed = pos_ref = 0
    for ref, spans, hyp, it, bl in zip(pos_refs, pos_spans, hyps_pos,
                                       pos_items, bias_pos):
        occ = ([(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
               if it.get("word") else [])
        r, p, f1 = zl.zh_hotword_recall_f1(occ, ref, hyp, bl)
        recalls.append(r)
        precs.append(p)
        f1s.append(f1)
        cers.append(zl.zh_cer(ref, hyp))
        b_cers.append(zl.zh_b_cer(ref, hyp, spans))
        u_cers.append(zl.zh_u_cer(ref, hyp, spans))
        pos_ed += edit_distance(ref, hyp)
        pos_ref += len(ref)
    antis, anti_ed, anti_ref = [], 0, 0
    for ref, hyp, bl in zip(anti_refs, hyps_anti, bias_anti):
        if any(zl._count_subseq(hyp, list(w)) > 0
               and zl._count_subseq(ref, list(w)) == 0 for w in bl):
            antis.append(1.0)
        else:
            antis.append(0.0)
        anti_ed += edit_distance(ref, hyp)
        anti_ref += len(ref)
    det = None
    if det_logs is not None:
        n_repl = [lg["n_replacements"] for lg in det_logs]
        sns = [rp["sn"] for lg in det_logs for rp in lg["replacements"]]
        det = {"items_with_repl": int(sum(1 for x in n_repl if x > 0)),
               "mean_repl": round(float(np.mean(n_repl)), 4) if n_repl
               else 0.0,
               "mean_sn": round(float(np.mean(sns)), 4) if sns else None}
    return _metric_block(recalls, f1s, precs, cers, b_cers, u_cers, antis,
                         pos_ed + anti_ed, pos_ref + anti_ref, det,
                         per_item={"recall": recalls, "precision": precs,
                                   "f1": f1s, "cer": cers,
                                   "anti_fa": antis})


# ---------------------------------------------------------------------------
# stage: smoke
# ---------------------------------------------------------------------------

def stage_smoke(args) -> int:
    device = get_device()
    bb = FireRedBackbone(MODEL_DIR, device)
    log(f"[smoke] vocab={bb.vocab_size} prompt_ids={len(bb.prompt_ids)}")
    wavs = sorted((R.AISH_ROOT / "wav" / "test").glob("*/*.wav"))[:4]
    waves = [load_wav(str(w)) for w in wavs]
    rows = _decode_chunk(bb, waves, return_text=True)
    ok = True
    for w, (units, confs, text) in zip(wavs, rows):
        ref_units = zh_lang.tokenize_zh(text)
        gran_ok = units == ref_units
        conf_ok = (len(confs) == len(units)
                   and all(0.0 < c <= 1.0 for c in confs))
        # Empty-decode gate: with the pre-fix prompt_len slice on HF's
        # gen-only sequences, short hypotheses came back as units==[] and
        # text=='' -- which made gran_ok/conf_ok pass VACUOUSLY ([]==[]),
        # letting the bug reach eval. Real AISHELL test wavs must decode to
        # non-empty hypotheses (the AFG path decodes the same wavs fine).
        nonempty_ok = len(units) > 0
        ok = ok and gran_ok and conf_ok and nonempty_ok
        log(f"[smoke] {w.stem}: units==tokenize_zh(text): {gran_ok} "
            f"conf aligned/in-range: {conf_ok} non-empty: {nonempty_ok} "
            f"n_units={len(units)}")
        if not gran_ok:
            log(f"[smoke]   text={text[:60]!r}")
            log(f"[smoke]   units={units[:12]}")
            log(f"[smoke]   tok  ={ref_units[:12]}")
    # boost processor sanity: bias decode must not crash and must stay
    # aligned; use a 2-word list drawn from the zh core pool.
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json")
                       .read_text(encoding="utf-8"))
    words = vocab["core"][:2]
    bias = cbcb_arms.build_boost_matrix(bb.tokenizer, [words], 1.0,
                                        bb.vocab_size)
    proc = cbcb_arms.HotwordBoostProcessor(bias.to(device))
    rows_b = _decode_chunk(bb, waves[:1], proc)
    boost_ok = (len(rows_b[0][0]) == len(rows_b[0][1])
                and len(rows_b[0][0]) > 0)
    ok = ok and boost_ok
    log(f"[smoke] boost processor decode: aligned={boost_ok} "
        f"hyp={''.join(rows_b[0][0])[:40]!r}")
    log(f"[smoke] PASS={ok}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# stage: eval
# ---------------------------------------------------------------------------

def _detector_cfg(args) -> cbcb_arms.CbcbConfig:
    return cbcb_arms.CbcbConfig(cv_mode=args.cv_mode, cv_th=args.cv_th)


def _correct_all(rows, bias_lists, cfg) -> tuple[list, list]:
    """CBCB-correct one set's decoded rows against per-item bias lists."""
    hyps, logs = [], []
    for (units, confs), bl in zip(rows, bias_lists):
        corrected, det = cbcb_arms.cbc_detect_and_correct(
            units, confs, bl, cached_g2p, cfg)
        hyps.append(corrected)
        logs.append(det)
    return hyps, logs


def stage_eval(args) -> int:
    device = get_device()
    bb = FireRedBackbone(MODEL_DIR, device)
    cfg = _detector_cfg(args)
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json")
                       .read_text(encoding="utf-8"))
    pos_waves, pos_items = harness_items("e2e_pos")
    anti_waves, anti_items = harness_items("e2e_anti")
    if args.limit_harness:
        pos_waves, pos_items = pos_waves[:args.limit_harness], \
            pos_items[:args.limit_harness]
        anti_waves, anti_items = anti_waves[:args.limit_harness], \
            anti_items[:args.limit_harness]
    seg_dur = {str(m["id"]): float(m.get("duration_s", 0.0))
               for m in json.loads((DATA_DIR / "segments" /
                                    "aishell_test.json").read_text())}
    pos_refs, pos_spans = [], []
    for it, w in zip(pos_items, pos_waves):
        r, s = zh_lang.build_spoken_reference_zh(
            it, seg_dur, audio_dur_s=float(len(w)) / 16000.0)
        pos_refs.append(r)
        pos_spans.append(s)
    anti_refs = [zh_lang.tokenize_zh(it.get("text", ""))
                 for it in anti_items]
    log(f"[eval] n_pos={len(pos_items)} n_anti={len(anti_items)} "
        f"seeds={args.seeds} N={args.n_sweep} alpha={args.cascade_alpha} "
        f"cv={cfg.cv_mode}/{cfg.cv_th if cfg.cv_mode == 'fixed' else 'ctv'}")

    # unbiased decode: shared by the cbcb arm across seeds/N (cached once).
    base_rows = decode_set_cached(
        bb, pos_waves, f"base_pos_rp{REP_PENALTY:g}", args.batch, REP_PENALTY)
    base_rows_anti = decode_set_cached(
        bb, anti_waves, f"base_anti_rp{REP_PENALTY:g}", args.batch,
        REP_PENALTY)

    # Sweep mirrors run_afgbias_firered.eval_harness: every seed at the
    # small operating points (0, 100), the first seed at the large ones
    # (Fig-4-style scalability points) -- same protocol as the AFG zh arm,
    # same 5 operating points {0,100,500,1000,2000}.
    small = tuple(n for n in (0, 100) if n in args.n_sweep)
    large = tuple(n for n in args.n_sweep if n not in (0, 100))
    sweep = [(s, n) for s in args.seeds for n in small]
    sweep += [(args.seeds[0], n) for n in large]

    for seed, n_bias in sweep:
        path = _results_path(seed)
        results = {"meta": {"seed": seed, "arms": list(ARMS),
                            "model": "FireRedASR-LLM-L (frozen)",
                            "cascade_alpha": args.cascade_alpha,
                            "rep_penalty": REP_PENALTY,
                            "batch": args.batch,
                            "cv_mode": cfg.cv_mode, "cv_th": cfg.cv_th,
                            "n_sweep": args.n_sweep,
                            "gpu": str(device)},
                   "seed_results": {}}
        if path.exists() and not args.no_cache:
            results = _load_json(path)
        prev_ns = [int(x) for x in results["meta"].get("n_sweep", [])]
        results["meta"]["n_sweep"] = sorted(set(prev_ns) | set(args.n_sweep))
        results["meta"]["seeds"] = sorted(
            set(results["meta"].get("seeds", [])) | {seed})
        bias_pos = build_bias_lists_zh_local(pos_items, vocab, n_bias,
                                             seed=seed)
        bias_anti = build_bias_lists_zh_local(anti_items, vocab, n_bias,
                                              seed=seed + 7919)
        blocks: dict = {}

        # --- arm cbcb: unbiased decode + detection/correction --------
        hyps_pos, logs_pos = _correct_all(base_rows, bias_pos, cfg)
        hyps_anti, logs_anti = _correct_all(base_rows_anti, bias_anti,
                                            cfg)
        blocks["cbcb"] = _evaluate(hyps_pos, hyps_anti, pos_refs,
                                   pos_spans, pos_items, bias_pos,
                                   anti_refs, anti_items, bias_anti,
                                   det_logs=logs_pos + logs_anti)

        # --- arm cbcb_cascade: boosted decode + correction -----------
        alpha = args.cascade_alpha
        casc_rows = decode_set_cached(
            bb, pos_waves,
            f"casc_pos_a{alpha:g}_rp{REP_PENALTY:g}_s{seed}_n{n_bias}",
            args.batch, REP_PENALTY, bias_lists=bias_pos, alpha=alpha)
        casc_rows_anti = decode_set_cached(
            bb, anti_waves,
            f"casc_anti_a{alpha:g}_rp{REP_PENALTY:g}_s{seed}_n{n_bias}",
            args.batch, REP_PENALTY, bias_lists=bias_anti, alpha=alpha)
        hyps_pos_c, logs_pos_c = _correct_all(casc_rows, bias_pos, cfg)
        hyps_anti_c, logs_anti_c = _correct_all(casc_rows_anti,
                                                bias_anti, cfg)
        blocks["cbcb_cascade"] = _evaluate(
            hyps_pos_c, hyps_anti_c, pos_refs, pos_spans, pos_items,
            bias_pos, anti_refs, anti_items, bias_anti,
            det_logs=logs_pos_c + logs_anti_c)

        results["seed_results"][str(n_bias)] = {
            **results["seed_results"].get(str(n_bias), {}), **blocks}
        _save_json(path, results)
        log(f"[eval] seed={seed} N={n_bias}: "
            + " | ".join(f"{a}: R={blocks[a]['hotword_recall']} "
                         f"FA={blocks[a]['anti_false_accept']} "
                         f"CER={blocks[a]['cer']}" for a in ARMS))
    return 0


# ---------------------------------------------------------------------------
# stage: analyze
# ---------------------------------------------------------------------------

def stage_analyze(args) -> int:
    seeds = args.seeds
    agg: dict = {}
    for seed in seeds:
        path = _results_path(seed)
        if not path.exists():
            log(f"[analyze] missing {path.name} -- skipped")
            continue
        blob = _load_json(path)
        for n_s, arms in blob.get("seed_results", {}).items():
            for arm, block in arms.items():
                agg.setdefault((int(n_s), arm), []).append(block)
    if not agg:
        log("[analyze] no results to aggregate")
        return 1
    summary = {}
    lines = ["# CBCB (Yang24) ZH-track summary (mean+-std over seeds)", ""]
    header = ("| N | arm | recall | F1 | precision | anti-FA | CER | "
              "B-CER | U-CER | overall CER | repl/item |")
    lines += [header, "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (n_bias, arm), blocks in sorted(agg.items()):
        def _ms(key):
            vals = [b[key] for b in blocks if b.get(key) is not None]
            return (round(float(np.mean(vals)), 4),
                    round(float(np.std(vals)), 4)) if vals else (None, None)
        keys = ("hotword_recall", "hotword_f1", "hotword_precision",
                "anti_false_accept", "cer", "b_cer", "u_cer",
                "overall_cer")
        means = {k: _ms(k) for k in keys}
        n_seeds = len(blocks)
        repl = _ms("det_mean_replacements") if "det_mean_replacements" \
            in blocks[0] else (None, None)
        summary[f"{n_bias}:{arm}"] = {
            "n_seeds": n_seeds,
            **{k: {"mean": v[0], "std": v[1]} for k, v in means.items()},
            "det_mean_replacements": {"mean": repl[0], "std": repl[1]},
        }

        def _cell(t):
            return f"{t[0]:.3f}+-{t[1]:.3f}" if t[0] is not None else "--"
        lines.append(
            f"| {n_bias} | {arm} | {_cell(means['hotword_recall'])} | "
            f"{_cell(means['hotword_f1'])} | "
            f"{_cell(means['hotword_precision'])} | "
            f"{_cell(means['anti_false_accept'])} | {_cell(means['cer'])} | "
            f"{_cell(means['b_cer'])} | {_cell(means['u_cer'])} | "
            f"{_cell(means['overall_cer'])} | "
            f"{repl[0] if repl[0] is not None else '--'} |")
    lines += ["", "Deviations: syllable bias model not reimplemented "
              "(Table-4-bounded, ~5% rel B-CER); cascade base = uniform "
              "logits boost (WFST-SF analog, alpha harness-side); BPE "
              "confidence expanded to tokenize_zh units. Paper numbers "
              "(CER -31.2%, B-CER -52%) are their protocol -- NOT "
              "comparable."]
    md = "\n".join(lines)
    _save_json(OUT_ROOT / "cbcb_zh_summary.json",
               {"meta": {"seeds": seeds}, "summary": summary})
    (OUT_ROOT / "cbcb_zh_summary.md").write_text(md, encoding="utf-8")
    log(f"[analyze] written -> {OUT_ROOT}/cbcb_zh_summary.{{json,md}}")
    print(md)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", default="all",
                        choices=("smoke", "eval", "analyze", "all"))
    parser.add_argument("--seeds", default=",".join(str(s)
                                                    for s in SEEDS_DEFAULT))
    parser.add_argument("--n-sweep", default=",".join(str(n)
                                                      for n in N_SWEEP_DEFAULT))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit-harness", type=int, default=0)
    parser.add_argument("--cascade-alpha", type=float,
                        default=CASCADE_ALPHA_DEFAULT)
    parser.add_argument("--cv-mode", choices=("ctv", "fixed"), default="ctv")
    parser.add_argument("--cv-th", type=float, default=0.5)
    parser.add_argument("--no-cache", action="store_true",
                        help="recompute per-seed results files (decode "
                             "cache under cache/ is always reused)")
    args = parser.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",") if s]
    args.n_sweep = [int(s) for s in args.n_sweep.split(",") if s]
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
