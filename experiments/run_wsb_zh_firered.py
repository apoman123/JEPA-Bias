"""WS-B ZH runner: JEPA/CAR gate arms + always_boost on the FireRedASR-LLM-L
canonical basis (``firered-zh-v1``, docs/ZH_CANONICAL_BASIS.md).

Fills the §F F.1b ZH-track cells that the Dec-23/26 artifacts could not
supply on one basis: ``car_word_gate`` (-> car_style), ``car_utt_gate``,
``jepa_utt_gate`` (-> jepa), ``jepa_word_gate`` (-> jepa_word) and a true
``always_boost`` (uniform-boost decode of the FULL bias list, replacing the
α=1.0 cascade proxy). Arm semantics, bias lists, gate scores and injection
lists are the run_v2_zh protocol VERBATIM -- only the decode backbone moves
to FireRedASR-LLM-L (the track's canonical basis), which is the whole point
of the WS-B multi-backbone workstream.

BACKBONE-AGNOSTIC GATE PROTOCOL (verified 2026-12-26, phase-2 mission):
the disc/CAR gate scores are genuinely hypothesis-free -- NOT a Whisper
first-pass proxy:

  * ``run_v2_zh.get_e2e_scores_zh`` (run_v2_zh.py:312-350) computes scores
    from ``rpe.score_words_sliding(model, waves, lists, nm_map, frontend,
    phoneme_vocab, char_vocab, g2p, ...)`` + ``rpe.car_scores_sliding(waves,
    lists, templates, frontend, g2p, ...)`` -- inputs are the harness
    WAVEFORMS, the bias word lists, the frozen verifier checkpoint
    (verifier_zh_p1), the TTS CAR templates and g2p. No ASR hypothesis,
    transcript or decoder text enters either path (verified against
    run_pivot_e2e.py:231+ signatures and bodies).
  * This runner therefore REUSES the Dec-23 score caches
    (``v2_ws3_bilingual/cache/e2e_scores_zh_s*_n*__v2zh_*.json``) and the
    calibration caches + cf4e191 rank-fallback thresholds
    (``run_v2_zh.compute_gate_thresholds_zh``) unchanged: the gate decides
    WHICH words to inject from acoustics+text only, and the backbone only
    appears at the injection/decode step. Reuse is exact, not a proxy.
  * Honest scope note: gate FPR calibration lives on the pivot_cal/gate
    splits (also ASR-free), and whether an injected word HELPS depends on
    the decoder -- that is a property of the method per backbone, not a
    measurement-basis deviation. The α boost magnitude is a harness-side
    hyperparameter on Qwen2 logits (same documented deviation class as
    run_cbcb_zh deviation #2; v2's alpha_gate=4.0 was grid-selected on
    Whisper pivot s3 and does not transfer across backbones).

Decode basis (canonical, pinned): FireRedASR-LLM-L frozen, greedy,
repetition_penalty 3.0 (``JEPA_REP_PENALTY``, default adopted 2026-12-26),
**batch 8 pinned -- batch is part of the decode cache tag** (within-FireRed
batch-composition sensitivity measured at ~0.0075 recall / ~0.011 cer,
docs/ZH_CANONICAL_BASIS.md §2(d)), post-2026-12-26 fixes, injected words
via ``cbcb_arms.HotwordBoostProcessor`` (uniform logits boost over each
item's injected-word subword ids -- the harness shallow-fusion mechanism
family; empty-injection items/chunks get NO processor == first-pass decode,
so fusion neutrality holds per item).

Evaluation runs at the SHARED zh_lang boundary
(``run_afgbias_firered._harness_metrics``: per-item recall/f1/precision +
macro cer + _count_subseq anti-FA vs the (seed,N) bias list + per_item
export + real pooled overall_cer) -- parity unit-tested against
``run_v2_zh.evaluate_block_zh`` / ``run_cbcb_zh._evaluate``.

Stages (one process per stage; GPU1 only -- never touch GPU0 or the
TCPGen chain):

  smoke   GPU sanity: 4 e2e_pos wavs unbiased + one boosted chunk;
          non-empty-decode gates (6448f7a discipline), boost alignment.
  eval    seeds x N x arms: gate injection lists (CPU, from caches) ->
          cached batch-8 rep3.0 decodes -> shared-boundary eval ->
          wsb_zh_results_s{seed}__wsbzh.json (per-seed, merge-safe).
          ``--alphas 0.4,2,4`` runs the always_boost alpha sweep (keys
          ``always_boost_a{alpha:g}``; the primary alpha keeps the bare
          arm key).
  analyze aggregate mean±std over seeds -> wsb_zh_summary.{json,md}.

Usage (server):
    CUDA_VISIBLE_DEVICES=1 ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_wsb_zh_firered.py --stage smoke
    CUDA_VISIBLE_DEVICES=1 ~/JEPA-Bias/.venv-gpu/bin/python \
        experiments/run_wsb_zh_firered.py --stage all --batch 8
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cbcb_arms  # noqa: E402
import run_afgbias_firered as R  # noqa: E402
import run_v2_core as V2C  # noqa: E402
import run_v2_zh as V2Z  # noqa: E402
import zh_lang  # noqa: E402
from afgbias_firered import FireRedBackbone  # noqa: E402
from common import DATA_DIR, OUT_DIR, log  # noqa: E402
from run_afgbias_firered import (MODEL_DIR, TRAIN_SEEDS,  # noqa: E402
                                 build_bias_lists_zh_local, get_device,
                                 harness_items)

OUT_ROOT = OUT_DIR / "wsb_zh"
CACHE_DIR = OUT_ROOT / "cache"
SEEDS_DEFAULT = list(TRAIN_SEEDS)
N_SWEEP_DEFAULT = (0, 100)
ARMS_DEFAULT = ("car_word_gate", "car_utt_gate", "jepa_utt_gate",
                "jepa_word_gate", "always_boost")
ALPHA_DEFAULT = 1.0     # harness-side on Qwen2 logits (docstring deviation
                        # note; v2 alpha_gate 4.0 is Whisper-side, not
                        # transferable). Stage-3 sweep: 0.4 / 2 / 4.
BATCH_DEFAULT = 8       # CANONICAL pin -- also part of the cache tag.
BASIS_ID = "firered-zh-v1"
FIXES_ERA = ("post-2026-12-26: 5f66c10 (pad zeroing + metric boundary), "
             "46068f7 (occ detection), 6448f7a (gen-only sequences), "
             "cf4e191 (utt-gate rank-fallback threshold)")
REV = "rev1"

# Fragment method mapping (scripts/unify_zh_numbers.py consumes these keys).
WSB_METHOD_MAP = {
    "car_word_gate": "car_style",
    "car_utt_gate": "car_utt_gate",
    "jepa_utt_gate": "jepa_utt",
    "jepa_word_gate": "jepa_word",
    "always_boost": "always_boost",
}


# ---------------------------------------------------------------------------
# gate protocol (run_v2_zh verbatim; backbone-agnostic -- see docstring)
# ---------------------------------------------------------------------------

def gate_ctx() -> dict:
    """Minimal ctx for :func:`run_v2_zh.compute_gate_thresholds_zh`.

    The threshold resolver reads only ``ctx["tag"]`` (cache stem) and
    ``len(ctx["cal_items"])`` (single-candidate calibration file name);
    the calibration blobs themselves are pure score files on disk. Loaded
    from ``inserted_zh/pivot_cal.json`` (json only -- no waveforms, no
    models, no ASR).
    """
    cal_items = json.loads(
        (DATA_DIR / "inserted_zh" / "pivot_cal.json").read_text(
            encoding="utf-8"))
    return {"tag": "v2zh", "cal_items": cal_items}


def resolve_thresholds(ns: tuple = (0, 100)) -> dict:
    """Deployment thresholds -- DELEGATES to the cf4e191 resolver.

    Same function, same caches, same rank-fallback rule as the v2 track
    (parity unit-tested in tests/unit/test_wsb_zh_firered.py).
    """
    return V2Z.compute_gate_thresholds_zh(gate_ctx(), V2Z.DEPLOY_FPR, ns=ns)


def load_e2e_scores(seed: int, n_bias: int, set_name: str) -> tuple:
    """Load the cached per-candidate (disc, car) gate-score rows.

    Cache-hit path of ``run_v2_zh.get_e2e_scores_zh`` verbatim. The scores
    are waveform+bias-list derived (verifier disc head / CAR templates) --
    backbone-agnostic, so the Dec-23 caches are valid inputs for a
    FireRed-basis run. FAILS LOUDLY when missing (recompute needs the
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

    ``run_v2_core.injection_lists`` is the single implementation shared by
    the EN/ZH v2 runners; the glue runner adds no gate logic of its own
    (arm semantics live there: car_word quantile, utt-max vs the cf4e191
    thresholds, CalibratedGate.verify for the word gate, full-list for
    always_boost).
    """
    disc_rows, car_rows = load_e2e_scores(seed, n_bias, set_name)
    bias = build_bias_lists_zh_local(items, vocab, n_bias,
                                     seed=seed if set_name == "pos"
                                     else seed + 7919)
    k = min(len(disc_rows), len(bias))
    return V2C.injection_lists(arm, disc_rows[:k], car_rows[:k], bias[:k],
                               thr, n_bias)


# ---------------------------------------------------------------------------
# decode (cached; batch is part of the tag -- canonical pin)
# ---------------------------------------------------------------------------

def cache_path_for(arm: str, alpha: float, seed: int, n: int,
                   set_name: str, batch: int, n_rows: int) -> Path:
    """Decode-cache path identifying EVERY decode-affecting knob.

    Tag contract (provenance unit-tested): arm / alpha / rep_penalty /
    seed / N / batch / set / rev marker / row count. The Dec-26 audit
    showed unstamped knobs (AFG batch) silently mixing decode eras --
    batch is therefore IN the tag here, not just in a sidecar.
    """
    tag = (f"wsb_{arm}_a{alpha:g}_rp{R.REP_PENALTY:g}_s{seed}_n{n}"
           f"_b{batch}_{set_name}_{REV}")
    return CACHE_DIR / f"dec_{tag}_n{n_rows}.json"


def load_decode_cache(path: Path, n_rows: int, rep: float, alpha: float,
                      batch: int) -> list[str]:
    """Load a decode cache; enforce the full provenance contract.

    Raises:
        RuntimeError: On rep_penalty / alpha / batch / row-count mismatch
            (a cache written under different decode knobs must never be
            reused silently).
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


def chunk_processor(bb, inj_chunk: list[list[str]], alpha: float):
    """HotwordBoostProcessor for one chunk, or None when nothing is injected.

    Fusion neutrality: a chunk with all-empty injection lists gets NO
    processor (bit-identical decode to the first pass); within a mixed
    chunk, empty-list items get all-zero boost rows (mathematically
    neutral -- ``cbcb_arms.build_boost_matrix`` leaves zero ids for empty
    word lists).
    """
    if not any(inj_chunk):
        return None
    bias = cbcb_arms.build_boost_matrix(bb.tokenizer, inj_chunk, alpha,
                                        bb.vocab_size)
    return cbcb_arms.HotwordBoostProcessor(bias.to(bb.device))


def decode_set_cached(bb, waves: list, arm: str, alpha: float, seed: int,
                      n: int, set_name: str, inj_lists: list[list[str]],
                      batch: int) -> list[str]:
    """Decode (or load cached) raw hypothesis texts for one arm config.

    Chunking mirrors ``run_afgbias_firered.decode_batch`` (contiguous
    slices, shared prompt -> identical input_ids per chunk); repetition
    penalty is passed EXPLICITLY from the module constant (never the
    decode_batch default-argument binding, which froze pre-env values).
    """
    path = cache_path_for(arm, alpha, seed, n, set_name, batch, len(waves))
    if path.exists():
        return load_decode_cache(path, len(waves), R.REP_PENALTY, alpha,
                                 batch)
    rows: list[str] = []
    t0 = time.time()
    for i0 in range(0, len(waves), batch):
        i1 = min(i0 + batch, len(waves))
        cw = [waves[i] for i in range(i0, i1)]
        proc = chunk_processor(bb, inj_lists[i0:i1], alpha)
        rows.extend(R.decode_batch(bb, cw, proc,
                                   repetition_penalty=R.REP_PENALTY))
        log(f"[wsb:{path.stem}] decoded {i1}/{len(waves)} "
            f"({time.time() - t0:.0f}s)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blob = {"rep_penalty": R.REP_PENALTY, "alpha": alpha, "batch": batch,
            "arm": arm, "seed": seed, "n": n, "set": set_name,
            "basis_id": BASIS_ID, "rev": REV, "rows": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return rows


# ---------------------------------------------------------------------------
# eval (shared zh_lang boundary)
# ---------------------------------------------------------------------------

def evaluate_blocks(pos_refs, pos_hyps_texts, pos_items, bias_pos,
                    anti_refs, anti_hyps_texts, bias_anti) -> dict:
    """One arm's metric block at the canonical boundary.

    Tokenizes raw decoded texts with ``run_afgbias_firered.
    _harness_hyp_tokens`` (the 5f66c10 fix site) and delegates to
    ``_harness_metrics`` -- the SAME function the AFG harness sweep uses,
    so per_item export / precision / pooled overall_cer / anti-FA rules
    are runner-agnostic (parity unit-tested 4 ways).
    """
    pos_hyps = R._harness_hyp_tokens(pos_hyps_texts)
    anti_hyps = R._harness_hyp_tokens(anti_hyps_texts)
    return R._harness_metrics(pos_refs, pos_hyps, pos_items, bias_pos,
                              anti_refs, anti_hyps, bias_anti)


def harness_refs():
    """Canonical refs for the inserted_zh harness (runner-identical build).

    Mirrors ``run_afgbias_firered.eval_harness``: spoken references with
    bias spans from the aishell_test segment durations + wav-length
    fallback; anti refs = tokenize_zh(text).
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


def _results_path(seed: int) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    return OUT_ROOT / f"wsb_zh_results_s{seed}__wsbzh.json"


# ---------------------------------------------------------------------------
# stage: smoke
# ---------------------------------------------------------------------------

def stage_smoke(args) -> int:
    device = get_device()
    bb = FireRedBackbone(MODEL_DIR, device)
    log(f"[smoke] vocab={bb.vocab_size} prompt_ids={len(bb.prompt_ids)} "
        f"rep={R.REP_PENALTY} batch={args.batch}")
    pos_waves, pos_items = harness_items("e2e_pos")
    wavs = pos_waves[:4]
    texts = R.decode_batch(bb, wavs, None,
                           repetition_penalty=R.REP_PENALTY)
    ok = all(len(t.strip()) > 0 for t in texts)
    log(f"[smoke] unbiased decode non-empty: {ok} "
        f"sample={texts[0][:40]!r}")
    # boosted chunk: one item with a real injection list, rest empty
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json"
                        ).read_text(encoding="utf-8"))
    inj = [list(vocab["core"][:3]), [], [], []]
    proc = chunk_processor(bb, inj[:1], args.alpha)
    proc_empty = chunk_processor(bb, [[]], args.alpha)
    neutrality = proc_empty is None
    texts_b = R.decode_batch(bb, wavs[:1], proc,
                             repetition_penalty=R.REP_PENALTY)
    boost_ok = len(texts_b[0].strip()) > 0
    log(f"[smoke] boost decode non-empty: {boost_ok} "
        f"empty-chunk processor None (neutrality): {neutrality} "
        f"sample={texts_b[0][:40]!r}")
    # gate protocol dry check (CPU): thresholds resolve from the caches
    thr = resolve_thresholds(ns=(0, 100))
    gate_ok = (isinstance(thr.get("car_word"), dict)
               and ("car", 0) in thr.get("utt", {})
               and thr.get("jepa_word_gate") is not None)
    log(f"[smoke] gate thresholds resolve (cf4e191 rule): {gate_ok} "
        f"utt keys={sorted(thr.get('utt', {}).keys())}")
    log(f"[smoke] PASS={ok and boost_ok and neutrality and gate_ok}")
    return 0 if (ok and boost_ok and neutrality and gate_ok) else 1


# ---------------------------------------------------------------------------
# stage: eval
# ---------------------------------------------------------------------------

def stage_eval(args) -> int:
    device = get_device()
    bb = FireRedBackbone(MODEL_DIR, device)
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
        f"rep={R.REP_PENALTY} ns={ns}")

    arms = list(args.arms) if args.arms else list(ARMS_DEFAULT)
    alphas = ([args.alpha] if not args.alphas
              else [args.alpha] + list(args.alphas))

    for seed in args.seeds:
        path = _results_path(seed)
        results = {"meta": {"basis_id": BASIS_ID,
                            "model": str(MODEL_DIR),
                            "rep_penalty": R.REP_PENALTY,
                            "batch": args.batch,
                            "primary_alpha": args.alpha,
                            "fixes_era": FIXES_ERA,
                            "git_head": _git_head(),
                            "gate_protocol": ("run_v2_zh thresholds "
                                              "(cf4e191 rank fallback) + "
                                              "Dec-23 e2e_scores caches "
                                              "(backbone-agnostic disc/CAR "
                                              "scores; see runner docstring)"),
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
        prev = results["meta"].get("n_sweep", [])
        results["meta"]["n_sweep"] = sorted(set(prev) | set(args.n_sweep))
        # merge arm/alpha coverage across runs (stage 2 primary + stage 3
        # sweep share the per-seed file; meta must reflect ALL of it)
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
                        bb, pos_waves, arm, alpha, seed, n, "pos",
                        inj_pos, args.batch)
                    hyps_anti = decode_set_cached(
                        bb, anti_waves, arm, alpha, seed, n, "anti",
                        inj_anti, args.batch)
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
    lines = ["# WS-B ZH (FireRedASR-LLM-L canonical basis) summary "
             "(mean+-std over seeds)", ""]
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
    lines += ["", f"Basis: {BASIS_ID} (docs/ZH_CANONICAL_BASIS.md) -- "
              "FireRedASR-LLM-L, rep3.0, batch pinned in cache tags, gate "
              "protocol = run_v2_zh verbatim (backbone-agnostic disc/CAR "
              "scores), shared zh_lang metric boundary.",
              "alpha: primary alpha keeps the bare arm key; sweep keys "
              "carry _a{alpha}. Gate-arm boost magnitude is a harness-side "
              "hyperparameter on Qwen2 logits (run_cbcb_zh deviation #2 "
              "class)."]
    md = "\n".join(lines)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = (OUT_ROOT / "wsb_zh_summary.json").with_suffix(".tmp")
    tmp.write_text(json.dumps({"meta": {"seeds": list(args.seeds),
                                        "basis_id": BASIS_ID},
                               "summary": summary},
                              ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(OUT_ROOT / "wsb_zh_summary.json")
    (OUT_ROOT / "wsb_zh_summary.md").write_text(md, encoding="utf-8")
    log(f"[analyze] written -> {OUT_ROOT}/wsb_zh_summary.{{json,md}}")
    print(md)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="all",
                    choices=("smoke", "eval", "analyze", "all"))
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
                    help="comma-separated sweep alphas (keys "
                         "_a{alpha}; e.g. 0.4,2,4 for the always_boost "
                         "true-cell sweep)")
    ap.add_argument("--batch", type=int, default=BATCH_DEFAULT,
                    help="decode batch (CANONICAL pin=8; part of cache tag)")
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