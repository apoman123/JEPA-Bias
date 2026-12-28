"""WS-C C2.4: WS2 CTC-arm zh parity -- Chinese CTC spotter acquisition +
zh CTC-score gate + DVPA activation gate on the zh harness.

Availability finding (2026-12-28): the DVPA-ZH / ctc-ZH blocker (no zh CTC
posteriors on the server; DVPA_ARM_NOTES.md "ZH track: BLOCKED on asset")
is RESOLVED at the asset level: ``jonatasgrosman/wav2vec2-large-xlsr-53-
chinese-zh-cn`` (Common Voice zh, CTC) is downloadable via hf-mirror and
its vocab.json is CHARACTER-LEVEL CJK (3,439 CJK tokens of 3,503; common
chars verified; blank = <pad> = id 0, same convention as the EN 960h
spotter). Download: models/wav2vec2-large-xlsr-53-chinese-zh-cn/
(logs/planrem_xlsr_dl.log).

This runner wires the zh side with the SAME disciplines as the EN arms:
  - statistics: (1) ``ctc_score`` = the incumbent ``ctc_ws_gate`` analog
    (blank-aware CTC Viterbi alignment, per-char length-normalized);
    (2) ``dvpa_conf`` = Lin et al. IS 2025 §2.3 activation (best-path log
    confidence - log(k_i), length-scaled threshold -- the DVPA mechanism
    proper, previously blocked on zh assets). Both share ONE forward pass
    per item (src/jepa_bias/integration/dyn_vocab.py + ws2_arms helpers,
    backbone-agnostic numpy).
  - calibration: zh hybrid-style split (cal items x 21 candidates via
    ``build_cal_candidate_lists_zh``, HYBRID_SEED), negative pool = all
    candidates except present@0, threshold = raw quantile at DEPLOY_FPR
    (same condition-alignment discipline as the CAR word gate / ctc_ws_gate
    / dvpa arms; deviation from the DVPA paper's dev-tuned tau documented
    as D3 in DVPA_ARM_NOTES.md).
  - sanity gates (EN ctccal precedent): blank-scan decode CER on cal
    items; pooled query-vs-distractor AUC; per-item spoken-vs-random
    control AUC (>= 0.65 gate).
  - OOV handling: pool words containing chars outside the spotter vocab
    are FLOORED (never fire) and counted -- an OOV char silently mapping
    to the blank id would inflate alignment scores.
  - e2e: zh harness protocol (N in {0,100}, 400/300 items, seed in
    args), bias lists via ``bias_lists_for_zh``, Whisper-zh decode via
    the harness convention, ``evaluate_block_zh``, comparison vs the
    recorded zh arms.

Frozen-backbone deviations for the DVPA arm follow dyn_vocab.py
D1-D3 + the unnumbered actuation deviation (the zh spotter is an
off-the-shelf CTC model, same role as D1).

Run (server): CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python
experiments/run_ws2_zh_ctc.py --stage all --seeds 20261221
Outputs: outputs/experiments/ws2/zh_ctc/{cal.json,e2e.json,summary.md};
log logs/planrem_zh_ctc.log
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common  # noqa: E402
import run_v2_core as v2  # noqa: E402
import ws2_arms as ws2  # noqa: E402
from jepa_bias.integration.dyn_vocab import (  # noqa: E402
    DVPA_CONF_FLOOR,
    dvpa_calibrate_log_tau,
    dvpa_fire_mask,
    dvpa_length_adjusted,
    dvpa_path_confidences,
)

OUT_DIR = common.OUT_DIR / "ws2" / "zh_ctc"
XLSR_DIR = common.REPO_ROOT / "models" / "wav2vec2-large-xlsr-53-chinese-zh-cn"
DEPLOY_FPR = v2.DEPLOY_FPR  # 0.01
N_CAND_HYB = 21  # EN hybrid-split discipline
CONTROL_AUC_GATE = 0.65


def log(msg: str) -> None:
    print(f"[zh-ctc {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _char_vocab(processor) -> dict[str, int]:
    return dict(processor.tokenizer.get_vocab())


def oov_words(words: list[str], vocab_chars: dict[str, int]) -> list[str]:
    return [w for w in words if any(c not in vocab_chars for c in w)]


def _score_item(model, processor, device, wav, words: list[str],
                blank_id: int, vocab_chars: dict[str, int]):
    """One forward pass -> (ctc_score row, dvpa_stat row, oov flags).

    Returns arrays aligned with ``words``; OOV words are floored on BOTH
    statistics (blank-id contamination guard).
    """
    import torch

    if not words:
        return np.zeros(0), np.zeros(0), []
    inputs = processor(audio=np.asarray(wav, dtype=np.float32),
                       sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    if "input_values" in inputs:  # fp16 spotter weights (ws2.load_ctc)
        inputs["input_values"] = inputs["input_values"].to(model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits[0].float()
    logp = torch.log_softmax(logits, dim=-1).cpu().numpy()
    char_ids, lens = ws2._word_char_ids(processor, words)
    raw = ws2.ctc_alignment_scores(logp, char_ids, lens, blank_id)
    ctc_scores = raw / np.maximum(lens, 1)  # per-char mean (EN arm rule)
    conf = dvpa_path_confidences(logp, char_ids, lens, blank_id)
    dvpa_stat = dvpa_length_adjusted(conf, lens.astype(np.float64))
    oov = oov_words(words, vocab_chars)
    if oov:
        oov_set = set(oov)
        ctc_scores = np.array([DVPA_CONF_FLOOR if w in oov_set else s
                               for w, s in zip(words, ctc_scores)])
        dvpa_stat = np.array([DVPA_CONF_FLOOR if w in oov_set else s
                              for w, s in zip(words, dvpa_stat)])
    return ctc_scores, dvpa_stat, oov


def _pooled_auc(scores: list[np.ndarray], labels: list[np.ndarray]) -> float:
    """Rank AUC over the pooled (score, label) stream (tie-averaged)."""
    s = np.concatenate([np.asarray(x) for x in scores])
    y = np.concatenate([np.asarray(x) for x in labels])
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def stage_cal(args: argparse.Namespace) -> int:
    import run_v2_zh
    vargs = argparse.Namespace(tag=args.tag, limit_pos=None, limit_anti=None,
                               checkpoint_dir=None)
    ctx = run_v2_zh.build_ctx_zh(vargs, need_model=False, need_asr=False)
    device = ctx["device"]
    model, processor = ws2.load_ctc(model_dir=XLSR_DIR, device=device)
    blank_id = ws2.resolve_blank_id(processor)
    vocab_chars = _char_vocab(processor)
    log(f"blank_id={blank_id}; vocab={len(vocab_chars)}")

    # --- sanity: blank-scan decode CER on a few cal items ---------------
    # NOTE: this scan is UNIDENTIFIABLE for blank identity. The argmax
    # stream essentially never emits <s>(1)/</s>(2) (317/344 frames are
    # <pad>(0) on the probe item), so blanks 1/2 collapse identically
    # and the scan cannot discriminate them. Blank identity is therefore
    # UNTESTED here: blank_id is the resolve_blank_id (<pad> convention,
    # same as the EN 960h spotter), validated only indirectly via the
    # gate sanity/control AUCs and e2e gains below (a wrong blank
    # scrambles the Viterbi alignment scores and collapses the AUCs).
    # The scan must never override the convention: only a uniquely
    # best, strictly-separated CER could do that.
    from jepa_bias.integration.dyn_vocab import ctc_greedy_decode

    def _levenshtein(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                               prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    scan_items = ctx["cal_items"][:6]
    scan_waves = ctx["cal_waves"][:6]
    cer_by_blank = {}
    for cand in (0, 1, 2):
        errs = tot = 0
        for wav, it in zip(scan_waves, scan_items):
            inputs = processor(audio=np.asarray(wav, dtype=np.float32),
                               sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()
                      if hasattr(v, "to")}
            import torch
            if "input_values" in inputs:
                inputs["input_values"] = inputs["input_values"].to(
                    model.dtype)
            with torch.inference_mode():
                logits = model(**inputs).logits[0]
            ids = ctc_greedy_decode(logits.float(), cand)
            hyp = processor.tokenizer.decode(list(ids), skip_special_tokens=True)
            ref = str(it.get("text", "")).replace(" ", "")
            hyp_c = "".join(c for c in hyp.replace(" ", "")
                            if "\u4e00" <= c <= "\u9fff")
            errs += _levenshtein(hyp_c, ref)
            tot += max(len(ref), 1)
        cer_by_blank[cand] = round(errs / max(tot, 1), 4)
    sorted_cer = sorted(cer_by_blank.values())
    # Only override the <pad> convention on a uniquely, strictly best
    # CER; tied CER (the unidentifiable case) keeps resolve_blank_id.
    if len(set(cer_by_blank.values())) > 1 and sorted_cer[1] > sorted_cer[0]:
        best_blank = min(cer_by_blank, key=cer_by_blank.get)
        log(f"blank scan CER: {cer_by_blank} -> best {best_blank}")
        if best_blank != blank_id:
            log(f"WARNING: resolved blank {blank_id} != CER-best {best_blank} "
                "-- using CER-best")
            blank_id = best_blank
    else:
        log(f"blank scan CER: {cer_by_blank} -> tied/unidentifiable; "
            f"keeping resolve_blank_id={blank_id}")

    # --- OOV coverage of the pool ---------------------------------------
    vocab = ctx["vocab"]
    pool = sorted(set(vocab["core"]) | set(vocab["distractors"]))
    oov = oov_words(pool, vocab_chars)
    log(f"pool OOV: {len(oov)}/{len(pool)} words (floored, never fire)")

    # --- hybrid-style calibration split ----------------------------------
    idx = run_v2_zh.cal_subset_indices_zh(ctx["cal_items"], 400, 400)
    items = [ctx["cal_items"][i] for i in idx]
    waves = [ctx["cal_waves"][i] for i in idx]
    e2e_hotwords = {str(it.get("word")) for it in ctx["pos_items"]
                    if it.get("word")}
    cand_words = run_v2_zh.build_cal_candidate_lists_zh(
        vocab, items, N_CAND_HYB, exclude_words=e2e_hotwords)
    classes = [it["class"] for it in items]

    ctc_rows, dvpa_rows, n_oov_items = [], [], 0
    for wav, words in zip(waves, cand_words):
        cs, ds, oov_i = _score_item(model, processor, device, wav, words,
                                    blank_id, vocab_chars)
        ctc_rows.append(cs)
        dvpa_rows.append(ds)
        n_oov_items += len(oov_i)
    log(f"calibration scored: {len(items)} items x {N_CAND_HYB} cands "
        f"(OOV candidate hits: {n_oov_items})")

    # negative pool: all candidates except present@0 (EN ctc/dvpa rule)
    def _neg_pool(rows):
        pool_s = []
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                if not (classes[i] == "present" and j == 0):
                    pool_s.append(float(v))
        return np.asarray(pool_s)

    # sanity AUCs: pooled query-vs-distractor (the EN-recorded weak-signal
    # stat) + per-item spoken-vs-random control (EN precedent 0.816).
    qd_pos, qd_neg = [], []
    for i, row in enumerate(ctc_rows):
        for j, v in enumerate(row):
            if classes[i] == "present" and j == 0:
                qd_pos.append(float(v))
            else:
                qd_neg.append(float(v))
    qd_auc = _pooled_auc([qd_pos, qd_neg],
                         [np.ones(len(qd_pos)), np.zeros(len(qd_neg))])
    # per-item control: true word vs the item's distractors (spoken-vs-random)
    ctrl = []
    for i, row in enumerate(ctc_rows):
        if classes[i] == "present" and len(row) > 1:
            ctrl.append(_pooled_auc([row[:1], row[1:]],
                                    [np.ones(1), np.zeros(len(row) - 1)]))
    control_auc = float(np.nanmean(ctrl)) if ctrl else float("nan")

    thr_ctc = float(np.quantile(_neg_pool(ctc_rows), 1.0 - DEPLOY_FPR))
    # dvpa_rows are ALREADY length-adjusted inside _score_item (k_i = char
    # length) -- do not re-adjust here.
    neg_adj = []
    for i, row in enumerate(dvpa_rows):
        for j, v in enumerate(row):
            if not (classes[i] == "present" and j == 0):
                neg_adj.append(float(v))
    log_tau = dvpa_calibrate_log_tau(np.asarray(neg_adj), DEPLOY_FPR)
    log(f"thresholds: ctc_score>={thr_ctc:.4f} | dvpa log_tau={log_tau:.4f}")

    out = {
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "spotter": str(XLSR_DIR),
            "spotter_source": "jonatasgrosman/wav2vec2-large-xlsr-53-"
                              "chinese-zh-cn via hf-mirror (availability "
                              "check 2026-12-28; char-level CJK vocab)",
            "blank_id": blank_id, "blank_scan_cer": cer_by_blank,
            "vocab_size": len(vocab_chars),
            "pool_oov_words": len(oov), "pool_size": len(pool),
            "n_cal_items": len(items), "n_cand": N_CAND_HYB,
            "deploy_fpr": DEPLOY_FPR,
            "sanity_auc_pooled_query_vs_distractor": round(qd_auc, 4)
            if qd_auc == qd_auc else None,
            "control_auc_per_item": round(control_auc, 4)
            if control_auc == control_auc else None,
            "control_gate": CONTROL_AUC_GATE,
            "control_gate_pass": bool(control_auc >= CONTROL_AUC_GATE)
            if control_auc == control_auc else False,
            "dvpa_deviations": "D1-D3 + unnumbered actuation deviation per "
                              "dyn_vocab.py (zh spotter = off-the-shelf CTC, "
                              "D1 role; tau calibrated, D3)",
        },
        "thresholds": {"ctc_score": thr_ctc, "dvpa_log_tau": log_tau},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cal.json").write_text(json.dumps(out, indent=1,
                                                 ensure_ascii=False))
    log(f"cal -> {OUT_DIR / 'cal.json'}")
    return 0


def stage_e2e(args: argparse.Namespace) -> int:
    import run_v2_zh
    import zh_lang
    cal = json.loads((OUT_DIR / "cal.json").read_text(encoding="utf-8"))
    thr_ctc = cal["thresholds"]["ctc_score"]
    log_tau = cal["thresholds"]["dvpa_log_tau"]
    blank_id = cal["meta"]["blank_id"]

    vargs = argparse.Namespace(tag=args.tag, limit_pos=None, limit_anti=None,
                               checkpoint_dir=None)
    ctx = run_v2_zh.build_ctx_zh(vargs, need_model=False, need_asr=True)
    asr, device = ctx["asr"], ctx["device"]
    model, processor = ws2.load_ctc(model_dir=XLSR_DIR, device=device)
    vocab_chars = _char_vocab(processor)
    seed = args.seeds[0]
    ns = [int(x) for x in args.n_sweep.split(",")]
    results: dict = {"meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "n_sweep": ns,
        "spotter": str(XLSR_DIR), "blank_id": blank_id,
        "variants": {"ctc_score": "EN ctc_ws_gate analog (per-char mean "
                                  "alignment logp >= thr)",
                     "dvpa_conf": "Lin et al. IS 2025 §2.3 activation "
                                  "(logconf - log k > log tau)"},
    }, "by_n": {}}

    for n_bias in ns:
        k_pos, k_anti = run_v2_zh.subset_for(
            n_bias, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
        pos_w, anti_w = ctx["pos_waves"][:k_pos], ctx["anti_waves"][:k_anti]
        pos_items = ctx["pos_items"][:k_pos]
        anti_items = ctx["anti_items"][:k_anti]
        pos_refs, pos_spans = ctx["pos_refs"][:k_pos], ctx["pos_spans"][:k_pos]
        anti_refs = ctx["anti_refs"][:k_anti]
        bias_pos, bias_anti, _nm = run_v2_zh.bias_lists_for_zh(seed, n_bias,
                                                               ctx)
        bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
        hyps_pos0 = run_v2_zh.first_pass_hypotheses_zh(
            asr, pos_w, f"b0_pos_n{k_pos}__{args.tag}")
        hyps_anti0 = run_v2_zh.first_pass_hypotheses_zh(
            asr, anti_w, f"b0_anti_n{k_anti}__{args.tag}")

        # score once per item; both statistics share the forward pass
        def _score_set(waves, lists):
            out = []
            for wav, words in zip(waves, lists):
                cs, ds, _ = _score_item(model, processor, device, wav, words,
                                        blank_id, vocab_chars)
                out.append((cs, ds))
            return out

        t0 = time.time()
        pos_scored = _score_set(pos_w, bias_pos)
        anti_scored = _score_set(anti_w, bias_anti)
        log(f"scored N={n_bias} sets in {time.time() - t0:.0f}s")
        # NOTE: the CTC model stays loaded across N iterations (the
        # _score_set closures bind it; `del model` inside the loop broke
        # the next iteration with a NameError). Freed after the loop.

        block: dict = {}
        for variant in ("ctc_score", "dvpa_conf"):
            def _inject(lists, scored):
                inj = []
                for bl, (cs, ds) in zip(lists, scored):
                    if not bl:
                        inj.append([])
                        continue
                    if variant == "ctc_score":
                        mask = cs >= thr_ctc
                    else:
                        # ds is ALREADY length-adjusted (k_i = char length,
                        # applied inside _score_item) -- fire directly.
                        mask = dvpa_fire_mask(ds, log_tau)
                    inj.append([w for w, m in zip(bl, mask.tolist()) if m])
                return inj

            inj_pos = _inject(bias_pos, pos_scored)
            inj_anti = _inject(bias_anti, anti_scored)
            hp = _decode_zh_ctc(asr, pos_w, bias_pos, inj_pos, seed, n_bias,
                                "pos", variant, args.tag, args.no_cache,
                                hyps_pos0)
            ha = _decode_zh_ctc(asr, anti_w, bias_anti, inj_anti, seed,
                                n_bias, "anti", variant, args.tag,
                                args.no_cache, hyps_anti0)
            b = run_v2_zh.evaluate_block_zh(
                f"zh_{variant}_b0", pos_refs, pos_spans, hp, pos_items,
                bias_pos, inj_pos, anti_refs, ha, anti_items, bias_anti,
                inj_anti)
            block[variant] = {k: v for k, v in b.items() if k != "per_item"}
            log(f"N={n_bias} {variant}: recall={b['hotword_recall']} "
                f"anti_fa={b['anti_false_accept']} f1={b['hotword_f1']}")
        results["by_n"][str(n_bias)] = block

    # comparison vs recorded zh arms
    cmp_path = (common.OUT_DIR / "v2_ws3_bilingual" /
                f"v2zh_results_s{seed}__{args.tag}.json")
    if cmp_path.exists():
        prev = json.loads(cmp_path.read_text(encoding="utf-8"))
        comp = {}
        for n_s, blk in prev.get("seed_results", {}).items():
            if n_s not in results["by_n"]:
                continue
            comp[n_s] = {arm: {k: v for k, v in blk[arm].items()
                               if k in ("hotword_recall", "hotword_f1",
                                        "anti_false_accept", "b_cer",
                                        "u_cer", "overall_cer", "b_wer",
                                        "u_wer", "overall_wer")}
                         for arm in blk}
        results["comparison_recorded_arms"] = comp

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "e2e.json").write_text(json.dumps(results, indent=1,
                                                 ensure_ascii=False))
    _render_summary(results, cal)
    return 0


def _decode_zh_ctc(asr, waves, bias_lists, inj_lists, seed, n_bias, set_name,
                   variant, tag, no_cache, hyps_first):
    """Harness-convention decode of gated injection lists (zh)."""
    import zh_lang
    cache_dir = common.OUT_DIR / "v2_ws3_bilingual" / "cache"
    path = cache_dir / (f"hyps_zhctc_s{seed}_n{n_bias}__{tag}_{set_name}"
                        f"_{variant}.json")
    if path.exists() and not no_cache:
        return json.loads(path.read_text(encoding="utf-8"))
    if not any(inj_lists):
        return hyps_first
    hyps, _t = asr.transcribe(waves, inj_lists, alpha_gate=v2.ALPHA_GATE_DEFAULT,
                              batch_size=8, language="zh",
                              tokenize_fn=zh_lang.tokenize_zh, bare_only=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(hyps, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log(f"decoded {len(waves)} {set_name} items variant={variant} N={n_bias}")
    return hyps


def _render_summary(results: dict, cal: dict) -> None:
    m = cal["meta"]
    lines = ["# C2.4 zh CTC parity -- Chinese CTC spotter + gates", "",
             f"spotter: {m['spotter_source']}",
             f"blank={m['blank_id']} (UNIDENTIFIABLE by blank-scan CER "
             f"{m['blank_scan_cer']}: candidates collapse identically -- "
             f"blank identity is the <pad> convention from "
             f"resolve_blank_id, validated only via AUC/e2e, not the scan); "
             f"vocab {m['vocab_size']}; pool OOV {m['pool_oov_words']}/"
             f"{m['pool_size']}",
             f"sanity AUC (pooled q-vs-d) {m['sanity_auc_pooled_query_vs_distractor']}"
             f"; control AUC {m['control_auc_per_item']} "
             f"(gate {m['control_gate']}: {m['control_gate_pass']})",
             f"thresholds: ctc_score >= {cal['thresholds']['ctc_score']:.4f} | "
             f"dvpa log_tau = {cal['thresholds']['dvpa_log_tau']:.4f}",
             "", "| N | variant | recall | F1 | anti_fa | b_cer | u_cer | "
             "overall_cer |", "|---|---|---|---|---|---|---|---|"]
    for n_s, block in results["by_n"].items():
        for variant, b in block.items():
            lines.append(f"| {n_s} | {variant} | {b.get('hotword_recall')} | "
                         f"{b.get('hotword_f1')} | "
                         f"{b.get('anti_false_accept')} | {b.get('b_cer')} | "
                         f"{b.get('u_cer')} | {b.get('overall_cer')} |")
    comp = results.get("comparison_recorded_arms", {})
    if comp:
        lines += ["", "## Recorded zh arms (same seed)", "",
                  "| N | arm | recall | F1 | anti_fa |",
                  "|---|---|---|---|---|"]
        for n_s, arms in comp.items():
            for arm, mm in arms.items():
                lines.append(f"| {n_s} | {arm} | {mm.get('hotword_recall')} | "
                             f"{mm.get('hotword_f1')} | "
                             f"{mm.get('anti_false_accept')} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
    log(f"summary -> {OUT_DIR / 'summary.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=("cal", "e2e", "all"))
    ap.add_argument("--seeds", default="20261221")
    ap.add_argument("--n-sweep", default="0,100")
    ap.add_argument("--tag", default="v2zh")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",")]
    if args.stage in ("cal", "all"):
        stage_cal(args)
    if args.stage in ("e2e", "all"):
        stage_e2e(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())