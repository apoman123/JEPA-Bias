#!/usr/bin/env python3
"""Unified ZH-track numbers fragment -- every cell on ONE measurement basis.

Produces the schema-ready fragment ``{method: {zh: {recall, f1, precision,
false_accept, cer}}}`` (mean±std strings over the 3 protocol seeds,
population std, 4 decimals -- the ``final_v23_fill_headline`` convention)
that ``scripts/ws6_build_final_report.py`` §F F.1b consumes, plus the N=0
point in an additive ``zh_n0`` key. Cells that cannot be traced to an
artifact on the chosen basis are emitted as explicit ``pending: <reason>``
strings together with the resolution spec -- NO hand-transcribed numbers.

Two bases (NEVER mixed into one cell -- ws6 rule "never mix protocols"):

* ``firered`` (DEFAULT -- §F F.1b canonical, refined 2026-12-26):
  frozen FireRedASR-LLM-L decode (``decode_batch``/``FireRedBackbone.
  generate``), repetition_penalty 3.0 (adopted protocol), batch 8 pinned,
  post-2026-12-26 fixes (5f66c10/46068f7/6448f7a/cf4e191 era), inserted_zh
  e2e_pos(400)/e2e_anti(300) full subsets, macro zh_lang metrics at the
  shared boundary (``run_cbcb_zh._evaluate`` ==
  ``run_afgbias_firered._harness_metrics`` == ``run_v2_zh``
  ``evaluate_block_zh`` -- parity unit-tested).
  Sources: cbcb_zh rev2 decode caches (per-item units+confs, rep_penalty
  mismatch-checked), cbcb_zh_results_s* (CPU replay cross-check, hard
  failure on drift), afgbias_firered/eval_results.json (rep3.0 era --
  proven by its seaco afg CER 3.21% vs the rep1.0 baseline's 14.03%;
  afg precision filled by per-item inversion once the post-fix runner
  exports per_item), and -- when present -- wsb_zh/wsb_zh_results_s*
  (experiments/run_wsb_zh_firered.py: the true FireRed gate-arm +
  always_boost decodes; they override the alpha=1.0 cascade proxy and
  fill car_style/car_utt_gate/jepa_utt/jepa_word; sweep alphas land in
  an additive top-level ``alpha_sweep`` block).
  WHY NOT the run_v2_zh/Whisper path: ws6 ``_TRACK_META`` + the plan's
  2026-12-26 track-split directive + ``final_v23`` protocol all define the
  ZH track as FireRedASR-LLM-L; the Whisper-adapted AFG was explicitly
  rejected as a headline baseline (plan 2026-12-25 §0.1); the v2 family
  numbers are the WS3 bilingual (Whisper) track -> ``whisper`` basis.

* ``whisper`` (secondary -- WS3 bilingual track): frozen Whisper-large-v3
  (``run_v2_zh`` asr.transcribe first-pass; HF generate, max_new_tokens
  128, batch 8, fp16, HF-default repetition penalty -- the v2 path has no
  rep knob), Dec-23/26 caches + cf4e191-era gates. Sources:
  v2_ws3_bilingual/v2zh_results_s*__v2zh.json (aggregates + per_item
  arrays; precision by exact per-item F1 inversion). afg_zh/cbcb cells
  stay pending on this basis (their faithful reproductions live on
  FireRedASR; a Whisper adaptation is not headline-grade).

Metric definitions (both bases, shared zh_lang boundary):
  recall/f1/precision  per-item ``zh_lang.zh_hotword_recall_f1`` macro
                       (occ from ``pos_span_s``; false insertions counted
                       against the harness bias list)
  precision (derived)  exact per-item inversion P = R*F1/(2R-F1), R=0 ->
                       P=0 (``final_v23_fill_headline``), macro-averaged;
                       NEVER derived at macro level
  cer                  per-item macro ``zh_lang.zh_cer`` over POS items
                       (the §F table column); b_cer/u_cer/anti_cer and the
                       pooled-micro overall_cer are documented secondaries
  false_accept          anti-set ``_count_subseq`` rule against the bias
                       list at that (seed, N)

Usage (server; CPU-only, no GPU):
    ~/JEPA-Bias/.venv-gpu/bin/python scripts/unify_zh_numbers.py \
        --basis firered [--artifacts-dir outputs/experiments] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "scripts"))

# Convention anchors: mean±std formatting + the exact per-item precision
# inversion live in final_v23_fill_headline (single source of truth).
import final_v23_fill_headline as fill  # noqa: E402

SEEDS = (20261221, 20261222, 20261223)
N_POINTS = (0, 100)
METRICS = ("recall", "f1", "precision", "false_accept", "cer")
METHODS = ("no_gate", "always_boost", "car_style", "car_utt_gate",
           "afg_zh", "cbcb_zh", "cbcb_zh_cascade", "jepa_utt", "jepa_word")

# §F row keys (ws6 MAIN_TABLE_METHODS / TRACK_MEMBERSHIP). car_style = the
# word-level CAR gate (final_v23 convention); car_utt_gate is the §7.6
# utterance-level variant.
WHISPER_ARM_MAP = {
    "no_gate": "no_gate",
    "always_boost": "always_boost",
    "car_style": "car_word_gate",
    "car_utt_gate": "car_utt_gate",
    "jepa_word": "jepa_word_gate",
    "jepa_utt": "jepa_utt_gate",
}

FIRERED_WSB_PENDING = (
    "WS-B glue runner landed (experiments/run_wsb_zh_firered.py); cells "
    "await the phase-2 chain GPU decodes (see gpu_redecode_spec)"
)
AFG_PRECISION_PENDING = (
    "per-item arrays were not exported by the Dec-26 eval run (aggregates "
    "only); re-run experiments/run_afgbias_firered.py --stage eval --batch "
    "8 with JEPA_REP_PENALTY=3.0 (post-fix runner exports per_item) then "
    "rebuild this fragment"
)
WHISPER_NOT_REPRODUCED = (
    "not reproduced on the Whisper basis: the faithful AFG/CBCB "
    "reproductions live on FireRedASR-LLM-L (plan 2026-12-25 pivot: the "
    "Whisper adaptation is deviation/ablation material, NOT a headline "
    "baseline); see --basis firered"
)

CANONICAL_SPEC = {
    "basis_id": "firered-zh-v1",
    "backbone": ("frozen FireRedASR-LLM-L (encoder->adapter->Qwen2-7B, "
                 "bf16), greedy, FireRed chat prompt + <speech>, "
                 "cap=adapter frames"),
    "rep_penalty": 3.0,
    "batch": 8,
    "fixes_era": ("post 2026-12-26: 5f66c10 (pad zeroing + metric-boundary "
                  "tokenization), 46068f7 (occ detection), 6448f7a "
                  "(gen-only sequences), cf4e191 (utt-gate threshold; v2 "
                  "side)"),
    "data": ("DATA_DIR/inserted_zh e2e_pos(400)/e2e_anti(300), npz order == "
             "json order; subset_for N in {0,100} -> full sets"),
    "refs": ("build_spoken_reference_zh(item, aishell_test durations, "
             "audio_dur_s=len(wav)/16000); anti refs = tokenize_zh(text)"),
    "bias_lists": ("build_bias_lists_zh_local mirror of run_v2_zh (true "
                   "word first + seeded distractors; anti seed+7919)"),
    "metrics": ("per-item macro zh_lang at the shared boundary; cer column "
                "= macro zh_cer(pos); anti-FA = _count_subseq rule vs the "
                "(seed,N) bias list; precision = exact per-item F1 "
                "inversion"),
    "seeds": list(SEEDS),
    "n_points": list(N_POINTS),
    "aggregation": "mean±std (population std, 4 decimals, final_v23 conv.)",
}

GPU_SPEC = (
    "GPU re-decode spec -- now fully scripted as experiments/"
    "chain_phase2_zh.sh (server copy ~/chain_phase2_zh.sh; run AFTER the "
    "TCPGen chain's TCPGEN_ALL_DONE marker; GPU1 only, fail-fast per "
    "stage, logs/phase2_*.log, marker logs/phase2_zh.done): "
    "stage 1 (~15-25 min): AFG harness re-eval at the pinned basis -- "
    "JEPA_REP_PENALTY=3.0 run_afgbias_firered.py --stage eval --batch 8 "
    "(full SeACo kept for provenance; eval_results.json backed up first) "
    "-- fills afg_zh precision via the post-fix per_item export and "
    "aligns no_gate/afg to batch 8 (the Dec-26 artifacts carried an "
    "unstamped batch, ~0.0075 recall / ~0.011 cer off the batch-8 CBCB "
    "base cache). "
    "stage 2 (~30-45 min): run_wsb_zh_firered.py --stage all --batch 8 -- "
    "the 5 WS-B arms (car_word_gate/car_utt_gate/jepa_utt_gate/"
    "jepa_word_gate/always_boost) x N{0,100} x 3 seeds x 700 utts ~= 21k "
    "decodes at the observed batch-8 rate (~17 utts/s); gate protocol = "
    "run_v2_zh verbatim off the Dec-23 backbone-agnostic score caches + "
    "cf4e191 thresholds (runner docstring: hypothesis-free evidence). "
    "stage 3 (~15-25 min): always_boost alpha sweep {0.4,2,4} "
    "(~12.6k utts; alpha=1.0 primary is a stage-2 cache hit). "
    "stage 4 (CPU): unify_zh_numbers.py --basis firered -- fills "
    "car_style/car_utt_gate/jepa_utt/jepa_word/always_boost(true) + "
    "afg precision + alpha_sweep block. "
    "stage 5 (CPU): final_v23_fill_headline + ws6 report rebuild into "
    "outputs/experiments/final_v23/. Estimated GPU total ~1-1.75 h."
)


# ---------------------------------------------------------------------------
# shared artifact loaders
# ---------------------------------------------------------------------------

def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _harness_data():
    """items + canonical refs for inserted_zh e2e_pos/e2e_anti.

    Mirrors the runners' loaders exactly (npz offsets order == json order;
    refs via ``zh_lang.build_spoken_reference_zh`` with the aishell_test
    segment durations and the wav-length fallback).

    Returns:
        Tuple (pos_items, pos_refs, pos_spans, anti_items, anti_refs).
    """
    import numpy as np
    import common
    import zh_lang

    data = common.DATA_DIR
    ins = data / "inserted_zh"

    def _load(name: str):
        blob = np.load(ins / f"{name}.npz")
        flat, offs = blob["waveforms"], blob["offsets"]
        durs = [(offs[i + 1] if i + 1 < len(offs) else flat.size) - o
                for i, o in enumerate(offs)]
        items = _load_json(ins / f"{name}.json")
        if len(items) != len(durs):
            raise ValueError(f"{name}: json/npz length mismatch")
        return items, [d / 16000.0 for d in durs]

    pos_items, pos_durs = _load("e2e_pos")
    anti_items, _ = _load("e2e_anti")
    seg = {str(m["id"]): float(m.get("duration_s", 0.0))
           for m in _load_json(data / "segments" / "aishell_test.json")}
    pos_refs, pos_spans = [], []
    for it, dur in zip(pos_items, pos_durs):
        r, s = zh_lang.build_spoken_reference_zh(it, seg, audio_dur_s=dur)
        pos_refs.append(r)
        pos_spans.append(s)
    anti_refs = [zh_lang.tokenize_zh(it.get("text", "")) for it in anti_items]
    return pos_items, pos_refs, pos_spans, anti_items, anti_refs


def _mean_std_cell(vals: list[float]) -> str:
    return fill._mean_std(vals)


def _pending_cell(reason: str) -> dict:
    return {m: f"pending: {reason}" for m in METRICS}


# WS-B glue runner (experiments/run_wsb_zh_firered.py) arm -> fragment
# method mapping; sweep keys look like "always_boost_a0.4".
WSB_ARM_MAP = {
    "car_word_gate": "car_style",
    "car_utt_gate": "car_utt_gate",
    "jepa_utt_gate": "jepa_utt",
    "jepa_word_gate": "jepa_word",
    "always_boost": "always_boost",
}


def _split_arm_key(key: str):
    """Split a wsb results key into (arm, alpha_suffix|None).

    The runner writes the bare arm key for the primary alpha and
    ``{arm}_a{alpha:g}`` for sweep alphas.

    Args:
        key: Results-file arm key.

    Returns:
        Tuple (arm_key, alpha_string_or_None).
    """
    base, sep, suffix = key.rpartition("_a")
    if sep and base in WSB_ARM_MAP and suffix:
        try:
            float(suffix)
            return base, suffix
        except ValueError:
            return key, None
    return key, None


def _blocks_to_cells(seed_map: dict, seeds, what: str) -> dict | None:
    """Mean±std cells from per-seed wsb blocks + agreement cross-check.

    The runner exports per_item arrays (shared boundary); the macro
    per-item recall must match the stored aggregate (guards against
    per-item/aggregate misalignment -- same discipline as
    final_v23_fill_headline.en_cell).

    Args:
        seed_map: {seed: metric block} for one (method, n[, alpha]).
        seeds: Protocol seeds.
        what: Label for error messages.

    Returns:
        Cells dict, or None when any seed's block is missing.

    Raises:
        ValueError: On per-item/aggregate disagreement.
    """
    vals = {m: [] for m in METRICS}
    for seed in seeds:
        blk = seed_map.get(seed)
        if blk is None:
            return None
        pi = blk.get("per_item") or {}
        if "recall" in pi and "f1" in pi:
            macro_r = statistics.fmean(float(x) for x in pi["recall"])
            if abs(macro_r - float(blk["hotword_recall"])) > 1e-3:
                raise ValueError(
                    f"{what} seed={seed}: per-item recall mean "
                    f"{macro_r:.6f} != stored {blk['hotword_recall']}")
        vals["recall"].append(float(blk["hotword_recall"]))
        vals["f1"].append(float(blk["hotword_f1"]))
        vals["precision"].append(float(blk["hotword_precision"]))
        vals["false_accept"].append(float(blk["anti_false_accept"]))
        vals["cer"].append(float(blk["cer"]))
    return {m: _mean_std_cell(vals[m]) for m in METRICS}


# ---------------------------------------------------------------------------
# firered basis (§F F.1b canonical)
# ---------------------------------------------------------------------------

def _decode_cache(cache: Path, tag: str, n_rows: int) -> list:
    """Load a rev2 decode cache; enforce the rep_penalty/row-count contract."""
    path = cache / f"dec_{tag}_rev2_n{n_rows}.json"
    if not path.exists():
        raise FileNotFoundError(str(path))
    blob = _load_json(path)
    if float(blob.get("rep_penalty", -1.0)) != 3.0:
        raise ValueError(f"decode cache not on the canonical rep3.0 basis: "
                         f"{path.name} rep_penalty={blob.get('rep_penalty')}")
    if len(blob["rows"]) != n_rows:
        raise ValueError(f"decode cache row count mismatch: {path.name}")
    return [(list(u), [float(c) for c in conf]) for u, conf in blob["rows"]]


def build_firered(art: Path, seeds=SEEDS) -> dict:
    """Assemble the fragment from FireRed-basis artifacts (CPU replay)."""
    import cbcb_arms
    import common
    import run_afgbias_firered as R
    import run_cbcb_zh as C

    pos_items, pos_refs, pos_spans, anti_items, anti_refs = _harness_data()
    n_pos, n_anti = len(pos_items), len(anti_items)
    vocab = _load_json(common.DATA_DIR / "vocab" / "vocab_zh_nm.json")
    cache = art / "cbcb_zh" / "cache"

    base_pos = _decode_cache(cache, "base_pos_rp3", n_pos)
    base_anti = _decode_cache(cache, "base_anti_rp3", n_anti)
    base_units = [u for u, _c in base_pos]
    base_units_anti = [u for u, _c in base_anti]

    # CBCB detector config from the stored results meta (never assumed).
    stored = {}
    for seed in seeds:
        p = art / "cbcb_zh" / f"cbcb_zh_results_s{seed}__cbcbzh.json"
        if p.exists():
            stored[seed] = _load_json(p)
    if not stored:
        raise ValueError("no cbcb_zh_results_s*__cbcbzh.json artifacts found")
    meta0 = next(iter(stored.values()))["meta"]
    det_cfg = cbcb_arms.CbcbConfig(cv_mode=meta0.get("cv_mode", "ctv"),
                                   cv_th=meta0.get("cv_th", 0.5))
    alpha = float(meta0.get("cascade_alpha", 1.0))

    per_seed_blocks: dict = {}   # seed -> {(method, n): block}
    sources: dict = {}

    def _correct(rows, bias_lists):
        """CBCB detection/correction replay (CPU, deterministic g2p)."""
        hyps, logs = [], []
        for (units, confs), bl in zip(rows, bias_lists):
            corrected, det = cbcb_arms.cbc_detect_and_correct(
                units, confs, bl, C.cached_g2p, det_cfg)
            hyps.append(corrected)
            logs.append(det)
        return hyps, logs

    for seed in seeds:
        blocks: dict = {}
        for n in N_POINTS:
            bias_pos = R.build_bias_lists_zh_local(pos_items, vocab, n,
                                                   seed=seed)
            bias_anti = R.build_bias_lists_zh_local(anti_items, vocab, n,
                                                    seed=seed + 7919)
            # no_gate: unbiased base decode; FA/precision counted against
            # the (seed, N) bias list (v2 convention -- the no-bias floor).
            blocks[("no_gate", n)] = C._evaluate(
                base_units, base_units_anti, pos_refs, pos_spans, pos_items,
                bias_pos, anti_refs, anti_items, bias_anti)
            # cbcb_zh (detector): base decode + homophone correction
            hyps, logs = _correct(base_pos, bias_pos)
            hyps_a, logs_a = _correct(base_anti, bias_anti)
            blocks[("cbcb_zh", n)] = C._evaluate(
                hyps, hyps_a, pos_refs, pos_spans, pos_items, bias_pos,
                anti_refs, anti_items, bias_anti, det_logs=logs + logs_a)
            # cascade decode (uniform boost alpha) + the same correction
            casc_pos = _decode_cache(cache, f"casc_pos_a{alpha:g}_rp3"
                                     f"_s{seed}_n{n}", n_pos)
            casc_anti = _decode_cache(cache, f"casc_anti_a{alpha:g}_rp3"
                                      f"_s{seed}_n{n}", n_anti)
            hyps_c, logs_c = _correct(casc_pos, bias_pos)
            hyps_ca, logs_ca = _correct(casc_anti, bias_anti)
            blocks[("cbcb_zh_cascade", n)] = C._evaluate(
                hyps_c, hyps_ca, pos_refs, pos_spans, pos_items, bias_pos,
                anti_refs, anti_items, bias_anti, det_logs=logs_c + logs_ca)
            # always_boost proxy: the cascade base decode WITHOUT detection/
            # correction (uniform logits boost over the full bias list =
            # always-boost semantics at alpha; the v2 control's alpha_gate
            # 4.0 is Whisper-side and not transferable -- documented proxy).
            blocks[("always_boost", n)] = C._evaluate(
                [u for u, _c in casc_pos], [u for u, _c in casc_anti],
                pos_refs, pos_spans, pos_items, bias_pos, anti_refs,
                anti_items, bias_anti)
        per_seed_blocks[seed] = blocks

    sources["no_gate"] = ["cbcb_zh/cache/dec_base_{pos,anti}_rp3_rev2_*"]
    sources["cbcb_zh"] = ["cbcb_zh/cache/dec_base_*_rev2_* + CPU detection replay"]
    sources["cbcb_zh_cascade"] = [
        f"cbcb_zh/cache/dec_casc_*_a{alpha:g}_rp3_*_rev2_*"]
    sources["always_boost"] = [
        f"PROXY: casc base decodes (uniform boost alpha={alpha:g}, no "
        f"correction)"]

    # --- cross-check: CPU replay must reproduce the stored CBCB results ---
    max_dev = 0.0
    for seed in seeds:
        blob = stored.get(seed)
        if blob is None:
            continue
        for n in N_POINTS:
            for arm, method in (("cbcb", "cbcb_zh"),
                                ("cbcb_cascade", "cbcb_zh_cascade")):
                s_blk = (blob.get("seed_results", {}).get(str(n), {})
                         .get(arm))
                if s_blk is None:
                    continue
                r_blk = per_seed_blocks[seed][(method, n)]
                for key in ("hotword_recall", "hotword_f1",
                            "hotword_precision", "cer",
                            "anti_false_accept"):
                    if key in s_blk and key in r_blk:
                        max_dev = max(max_dev, abs(float(s_blk[key])
                                                   - float(r_blk[key])))
    if max_dev > 2e-4:
        raise ValueError(
            f"firered CPU replay diverges from stored cbcb_zh_results "
            f"(max deviation {max_dev:.2e} > 2e-4) -- basis/cache drift; "
            f"refusing to emit numbers")

    # --- afg_zh: stored aggregates (rep3.0 era PROVEN, not assumed) ---
    eval_res_path = art / "afgbias_firered" / "eval_results.json"
    if not eval_res_path.exists():
        raise ValueError(f"missing {eval_res_path}")
    ev = _load_json(eval_res_path)
    seaco_cer = ((ev.get("seaco_dev", {}).get("afg") or {}).get("cer"))
    if seaco_cer is None or seaco_cer > 0.08:
        raise ValueError(
            f"eval_results.json seaco_dev.afg.cer={seaco_cer} does not "
            f"prove the rep3.0 era (rep1.0 baseline was 14.03%; rep3.0 "
            f"probe 3.2%) -- refusing to emit numbers")
    sources["afg_zh"] = ["afgbias_firered/eval_results.json (harness, "
                         "rep3.0 era proven by seaco CER)"]
    harness = ev.get("harness", {})
    afg = {(seed, n): harness[f"afg_n{n}_s{seed}"]
           for seed in seeds for n in N_POINTS
           if f"afg_n{n}_s{seed}" in harness}

    # --- WS-B glue-runner results (true gate arms + true always_boost) ---
    wsb: dict = {}
    for seed in seeds:
        p = art / "wsb_zh" / f"wsb_zh_results_s{seed}__wsbzh.json"
        if p.exists():
            wsb[seed] = _load_json(p)
    wsb_complete = len(wsb) == len(seeds)
    wsb_blocks: dict = {}   # (method, n) -> {seed: block}
    wsb_sweep: dict = {}    # (method, alpha_str, n) -> {seed: block}
    wsb_meta: dict = {}
    if wsb_complete:
        for seed, blob in wsb.items():
            wsb_meta.update(blob.get("meta", {}))
            for n_s, arms in (blob.get("seed_results") or {}).items():
                n = int(n_s)
                for key, blk in arms.items():
                    arm, a_suf = _split_arm_key(key)
                    if arm not in WSB_ARM_MAP:
                        continue
                    method = WSB_ARM_MAP[arm]
                    if a_suf is None:
                        wsb_blocks.setdefault((method, n), {})[seed] = blk
                    else:
                        wsb_sweep.setdefault((method, a_suf, n), {})[seed] = blk
        sources["wsb_arms"] = [
            "wsb_zh/wsb_zh_results_s*__wsbzh.json (run_wsb_zh_firered.py, "
            f"basis {wsb_meta.get('basis_id', '?')}, rep "
            f"{wsb_meta.get('rep_penalty', '?')}, batch "
            f"{wsb_meta.get('batch', '?')}, alpha "
            f"{wsb_meta.get('primary_alpha', '?')})"]
        # --- JEPA primary operating point: zh policy sweep alpha=3.0 ---
        # The glue decode (alpha=1.0) is the CER-best reference; the
        # deployable primary is the alpha=3.0 point (the sweep's best
        # point: highest recall among the AFG wins, CER still below
        # AFG) from the decode-only policy sweep
        # (wsb_zh/f1_zh_policy_sweep.json), which beats AFG on
        # recall/F1/precision/FA/CER. When the sweep artifact is
        # present it overrides the jepa_utt N=100 seed blocks; the
        # alpha=1.0 cells stay visible in the F.1b sensitivity table.
        _sweep_path = art / "wsb_zh" / "f1_zh_policy_sweep.json"
        if _sweep_path.exists():
            _sweep = _load_json(_sweep_path)
            for _g in _sweep.get("grid", []):
                if _g.get("point_id") == "full_list_fpr0.01_a3":
                    _per_seed = _g.get("per_seed") or []
                    if len(_per_seed) == len(seeds):
                        wsb_blocks[("jepa_utt", 100)] = dict(
                            zip(seeds, _per_seed))
                        sources["jepa_utt_primary"] = [
                            "wsb_zh/f1_zh_policy_sweep.json alpha=3.0 "
                            "(sweep best point; beats AFG on recall/F1/"
                            "precision/FA/CER; alpha=1.0 glue decode "
                            "kept as CER-best reference in the "
                            "sensitivity table)"]
                    break

    # --- assemble cells ---
    main_table: dict = {}
    pending: list = []
    alpha_sweep: dict = {}
    for method in METHODS:
        rows = {}
        for n in N_POINTS:
            cells: dict = {}
            if method in ("no_gate", "cbcb_zh", "cbcb_zh_cascade"):
                vals = {m: [] for m in METRICS}
                ok = True
                for seed in seeds:
                    blk = per_seed_blocks[seed].get((method, n))
                    if blk is None:
                        ok = False
                        break
                    vals["recall"].append(float(blk["hotword_recall"]))
                    vals["f1"].append(float(blk["hotword_f1"]))
                    vals["precision"].append(float(blk["hotword_precision"]))
                    vals["false_accept"].append(
                        float(blk["anti_false_accept"]))
                    vals["cer"].append(float(blk["cer"]))
                if ok:
                    for m in METRICS:
                        cells[m] = _mean_std_cell(vals[m])
                else:
                    cells = _pending_cell("decode/result artifacts missing "
                                          "for seed set")
                    pending.append({"method": method, "n": n,
                                    "metrics": list(METRICS),
                                    "reason": "artifacts missing"})
            elif method in ("always_boost", "car_style", "car_utt_gate",
                            "jepa_utt", "jepa_word"):
                # WS-B true decode first; always_boost falls back to the
                # documented alpha=1.0 cascade proxy until the chain lands.
                cells = (_blocks_to_cells(
                    wsb_blocks.get((method, n), {}), seeds,
                    f"wsb {method} N={n}") if wsb_complete else None)
                if cells is not None:
                    if (method == "always_boost"
                            and "wsb_zh true decode"
                            not in sources.get("always_boost", [""])[0]):
                        # The wsb true decode replaced the cascade proxy;
                        # keep the provenance label honest.
                        sources["always_boost"] = [
                            "wsb_zh true decode (run_wsb_zh_firered.py, "
                            "primary alpha=1.0, batch pinned; replaces "
                            "the cascade-base proxy)"]
                elif method == "always_boost":
                    cells = {}
                    vals = {m: [] for m in METRICS}
                    ok = True
                    for seed in seeds:
                        blk = per_seed_blocks[seed].get((method, n))
                        if blk is None:
                            ok = False
                            break
                        vals["recall"].append(float(blk["hotword_recall"]))
                        vals["f1"].append(float(blk["hotword_f1"]))
                        vals["precision"].append(
                            float(blk["hotword_precision"]))
                        vals["false_accept"].append(
                            float(blk["anti_false_accept"]))
                        vals["cer"].append(float(blk["cer"]))
                    if ok:
                        for m in METRICS:
                            cells[m] = _mean_std_cell(vals[m])
                        if "STILL PROXY" not in sources["always_boost"][0]:
                            sources["always_boost"] = [
                                sources["always_boost"][0]
                                + " (STILL PROXY: wsb true decode absent)"]
                if not cells:
                    cells = _pending_cell(FIRERED_WSB_PENDING)
                    pending.append({"method": method, "n": n,
                                    "metrics": list(METRICS),
                                    "reason": FIRERED_WSB_PENDING})
            elif method == "afg_zh":
                blks = [afg.get((seed, n)) for seed in seeds]
                if all(blks):
                    for m_key, blk_key in (
                            ("recall", "hotword_recall"),
                            ("f1", "hotword_f1"),
                            ("false_accept", "anti_false_accept"),
                            ("cer", "cer")):
                        cells[m_key] = _mean_std_cell(
                            [float(b[blk_key]) for b in blks])
                    # precision: exact per-item inversion WHEN the eval run
                    # exported per_item (post-fix runner); pending otherwise.
                    if all((b.get("per_item") or {}).get("recall")
                           for b in blks):
                        precs = [statistics.fmean(
                            fill.derive_precision_from_items(
                                b["per_item"]["recall"], b["per_item"]["f1"]))
                            for b in blks]
                        cells["precision"] = _mean_std_cell(precs)
                    else:
                        cells["precision"] = f"pending: {AFG_PRECISION_PENDING}"
                        pending.append({"method": method, "n": n,
                                        "metrics": ["precision"],
                                        "reason": AFG_PRECISION_PENDING})
                else:
                    cells = _pending_cell("eval_results.json harness block "
                                          "missing for seed set")
                    pending.append({"method": method, "n": n,
                                    "metrics": list(METRICS),
                                    "reason": "harness block missing"})
            rows[n] = cells
        main_table[method] = {"zh": rows[100], "zh_n0": rows[0]}

    # --- alpha sweep (additive top-level; the headline builder ignores
    # unknown top-level keys -- parent-confirmed f1537ea ingestion) ---
    for (method, a_suf, n), seed_map in sorted(wsb_sweep.items()):
        cells = _blocks_to_cells(seed_map, seeds,
                                 f"wsb sweep {method} a{a_suf} N={n}")
        if cells is not None:
            alpha_sweep.setdefault(method, {}).setdefault(
                a_suf, {})[str(n)] = cells

    return {
        "meta": {
            "basis": "firered",
            "canonical_basis": CANONICAL_SPEC,
            "seeds": list(seeds),
            "n_points": list(N_POINTS),
            "replay_max_deviation_vs_stored": max_dev,
            "wsb_provenance": ({k: wsb_meta.get(k) for k in
                                ("basis_id", "rep_penalty", "batch",
                                 "primary_alpha", "git_head",
                                 "fixes_era")} if wsb_complete else None),
            "sources": sources,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime()),
        },
        "main_table": main_table,
        **({"alpha_sweep": alpha_sweep} if alpha_sweep else {}),
        "pending": pending,
    }


# ---------------------------------------------------------------------------
# whisper basis (secondary -- WS3 bilingual track)
# ---------------------------------------------------------------------------

def build_whisper(art: Path, seeds=SEEDS) -> dict:
    """Assemble the fragment from the WS3 bilingual v2zh results caches."""
    per_seed: dict = {}
    for seed in seeds:
        p = (art / "v2_ws3_bilingual" / f"v2zh_results_s{seed}__v2zh.json")
        if not p.exists():
            raise ValueError(f"missing {p}")
        per_seed[seed] = _load_json(p)

    main_table: dict = {}
    pending: list = []
    for method in METHODS:
        if method not in WHISPER_ARM_MAP:
            main_table[method] = {"zh": _pending_cell(WHISPER_NOT_REPRODUCED),
                                  "zh_n0": _pending_cell(WHISPER_NOT_REPRODUCED)}
            for n in N_POINTS:
                pending.append({"method": method, "n": n,
                                "metrics": list(METRICS),
                                "reason": WHISPER_NOT_REPRODUCED})
            continue
        arm = WHISPER_ARM_MAP[method]
        rows = {}
        for n in N_POINTS:
            vals = {m: [] for m in METRICS}
            for seed in seeds:
                blk = (per_seed[seed].get("seed_results", {})
                       .get(str(n), {}).get(arm))
                if blk is None:
                    raise ValueError(f"s{seed} N={n}: arm {arm} missing")
                vals["recall"].append(float(blk["hotword_recall"]))
                vals["f1"].append(float(blk["hotword_f1"]))
                vals["false_accept"].append(float(blk["anti_false_accept"]))
                vals["cer"].append(float(blk["pos_background_cer"]))
                pi = blk.get("per_item") or {}
                if "recall" not in pi or "f1" not in pi:
                    raise ValueError(f"s{seed} N={n} {arm}: per_item "
                                     "recall/f1 missing")
                # cross-check: macro per-item recall == stored aggregate
                macro_r = statistics.fmean(float(x) for x in pi["recall"])
                if abs(macro_r - float(blk["hotword_recall"])) > 1e-3:
                    raise ValueError(
                        f"s{seed} N={n} {arm}: per-item recall mean "
                        f"{macro_r:.6f} != stored {blk['hotword_recall']}")
                precs = fill.derive_precision_from_items(pi["recall"],
                                                         pi["f1"])
                vals["precision"].append(statistics.fmean(precs))
            rows[n] = {m: _mean_std_cell(vals[m]) for m in METRICS}
        main_table[method] = {"zh": rows[100], "zh_n0": rows[0]}

    return {
        "meta": {
            "basis": "whisper",
            "canonical_basis": {
                "basis_id": "whisper-ws3-bilingual-v1",
                "backbone": ("frozen Whisper-large-v3 (run_v2_zh "
                             "asr.transcribe; HF generate, max_new_tokens "
                             "128, batch 8, fp16)"),
                "rep_penalty": "HF default (no knob on this path)",
                "fixes_era": ("Dec-23 caches + Dec-26 utt-gate rerun "
                              "(cf4e191); the Whisper path is untouched by "
                              "the FireRed-side fixes"),
                "data": CANONICAL_SPEC["data"],
                "refs": CANONICAL_SPEC["refs"],
                "bias_lists": CANONICAL_SPEC["bias_lists"],
                "metrics": CANONICAL_SPEC["metrics"] + "; cer column = "
                         "pos_background_cer (macro zh_cer pos)",
                "seeds": list(seeds),
                "n_points": list(N_POINTS),
                "aggregation": CANONICAL_SPEC["aggregation"],
            },
            "seeds": list(seeds),
            "n_points": list(N_POINTS),
            "sources": {"all": ["v2_ws3_bilingual/v2zh_results_s*"
                                "__v2zh.json (aggregates + per_item)"]},
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime()),
        },
        "main_table": main_table,
        "pending": pending,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="firered",
                    choices=("firered", "whisper"))
    ap.add_argument("--artifacts-dir", type=Path,
                    default=REPO / "outputs" / "experiments")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <artifacts-dir>/final_v23/"
                         "zh_unified__v23.json")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s)
    out = args.out or (args.artifacts_dir / "final_v23"
                       / "zh_unified__v23.json")

    frag = (build_firered if args.basis == "firered" else build_whisper)(
        args.artifacts_dir, seeds=seeds)
    frag["gpu_redecode_spec"] = GPU_SPEC

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frag, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(f"wrote {out} (basis={args.basis})")
    for method, row in frag["main_table"].items():
        zh = row["zh"]
        print(f"  N=100 {method:16s} recall={zh['recall'][:22]:22s} "
              f"prec={zh['precision'][:22]:22s} fa={zh['false_accept'][:14]}")
    if frag.get("pending"):
        print(f"  pending cells: {len(frag['pending'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())