"""WS-C C2.4: WS2 LM-arm zh parity (zh char-LM on AISHELL-1 train transcripts).

Audit §2.1(e): "zh parity: a zh char-LM on AISHELL-1 train transcripts is
trivial to add; currently the arm is EN-only." The ZH v2 harness
(``run_v2_zh.py``) freezes **Whisper-large-v3** as its ASR base (~5GB,
light), so the LM arm runs here are light GPU work -- NOT FireRedASR runs.

This standalone runner mirrors the zh harness protocol WITHOUT editing
``run_v2_zh.py`` (Agent A's wsd chain is running against it -- no shared
file edits while in flight):

  stage lm     build the zh char n-gram LM (orders 1-4, Jelinek-Mercer
               interp 0.5 decay, add-alpha 0.5 -- SAME recipe as the EN
               arm, CJK alphabet) over AISHELL-1 **train-split**
               transcripts only (dev/test excluded -- the harness
               backgrounds come from aishell_test segments; hard split
               filter, counted+logged), scoring the zh vocab pool
               (core+distractors). Cache: ws2/lm_word_scores_zh.json.
  stage select beta grid on an ANTI-INCLUSIVE subset (60 pos / 60 anti,
               n_bias=50, seed 31 -- mirrors EN select_beta but with
               enough anti items + list size for anti_FA to be
               informative; the EN selection degenerated to F1-max on
               30/15 @ n_bias=10 where anti_FA=0 everywhere). Grid
               extends beyond the EN boundary value 8: {1,2,4,8,12,16,
               24,32}. Criterion mirrors EN: hotword_f1 - anti_fa,
               tie-break f1. Per-beta recall/FA curve saved (C2.1
               deliverable shared with zh).
  stage e2e    full zh harness protocol (N in {0,100}, 400/300 items,
               seed 20261221) at beta in {selected, 4.0 (magnitude-
               matched to ALPHA_GATE_DEFAULT)}: evaluate_block_zh;
               comparison table vs the recorded zh arms (always_boost /
               jepa gates) from v2zh_results.

Decode path = the harness's own: ``asr.transcribe(..., language="zh",
tokenize_fn=zh_lang.tokenize_zh, bare_only=True,
word_weights_per_item=lm_rel_weights(...))``; hypothesis caches follow
the harness naming (``hyps_zhlm_...`` under the v2_ws3_bilingual cache).

Run (server): CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python
experiments/run_ws2_zh_lm.py --stage all --seeds 20261221
Outputs: outputs/experiments/ws2/zh_lm/{lm_build.json,select.json,
e2e.json,summary.md,beta_curve.csv}; log logs/planrem_zh_lm.log
"""

from __future__ import annotations

import argparse
import json
import re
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
import ws2_arms as ws2  # noqa: E402

OUT_DIR = common.OUT_DIR / "ws2" / "zh_lm"
# Arrow datasets live under REPO/data/hf (cf. ws2_arms.LM_ARROW_GLOB);
# DATA_DIR is experiments/data (vocab/segments/inserted sets).
AISHell_GLOB = str(common.REPO_ROOT / "data" / "hf" / "aishell1" / "data-*.arrow")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LM_ORDERS = (1, 2, 3, 4)
LM_INTERP_WEIGHT = 0.5
LM_SMOOTH_ALPHA = 0.5
PAD = "^" * (max(LM_ORDERS) - 1)
BETA_GRID = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
SELECT_N_POS, SELECT_N_ANTI, SELECT_N_BIAS, SELECT_SEED = 60, 60, 50, 31
MAGNITUDE_MATCH_BETA = 4.0  # == ALPHA_GATE_DEFAULT (audit §2.1(c))


def log(msg: str) -> None:
    print(f"[zh-lm {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# zh char LM (same recipe as ws2_arms EN LM, CJK alphabet, AISHELL source)
# ---------------------------------------------------------------------------

def _iter_aishell_train_texts() -> tuple[list[str], dict]:
    """Stream AISHELL-1 TRAIN-split transcripts (split filter is hard)."""
    import glob as _glob

    import pyarrow as pa
    import pyarrow.ipc as ipc

    texts: list[str] = []
    stats = {"shards": 0, "rows_total": 0, "train": 0, "excluded_non_train": 0}
    for path in sorted(_glob.glob(AISHell_GLOB)):
        stats["shards"] += 1
        with pa.memory_map(path) as src:
            try:
                reader = ipc.open_stream(src)
                batches = ws2._iter_stream(reader)
            except Exception:  # noqa: BLE001
                src.seek(0)
                fr = ipc.open_file(src)
                batches = (fr.get_batch(i) for i in range(fr.num_batches))
            for batch in batches:
                if "split" not in batch.schema.names:
                    continue
                splits = batch.column("split").to_pylist()
                row_texts = batch.column("text").to_pylist()
                stats["rows_total"] += len(splits)
                for t, s in zip(row_texts, splits):
                    if s == "train":
                        texts.append(t)
                        stats["train"] += 1
                    else:
                        stats["excluded_non_train"] += 1
    return texts, stats


def _zh_chars(text: str) -> str:
    return "".join(CJK_RE.findall(text))


def build_zh_lm(texts: list[str]) -> tuple[dict, dict, dict]:
    """Char n-gram counts + totals + alphabet stats (EN recipe, CJK)."""
    counts: dict[int, dict] = {k: {} for k in LM_ORDERS}
    totals: dict[int, int] = {}
    alphabet: set[str] = set()
    for text in texts:
        chars = _zh_chars(text)
        if not chars:
            continue
        alphabet.update(chars)
        stream = PAD + chars + "$"
        for order in LM_ORDERS:
            bucket = counts[order]
            for i in range(order - 1, len(stream)):
                key = stream[i - order + 1: i + 1]
                bucket[key] = bucket.get(key, 0) + 1
    for order in LM_ORDERS:
        totals[order] = sum(counts[order].values())
    stats = {"n_texts": len(texts), "n_chars_vocab": len(alphabet)}
    return counts, totals, stats


def zh_lm_score_word(counts: dict, totals: dict, word: str,
                     vocab_size: int) -> float:
    """Mean per-char log2-prob (JM interp + add-alpha; EN recipe, CJK)."""
    chars = _zh_chars(word)
    if not chars:
        return -20.0
    stream = PAD + chars
    weights = [LM_INTERP_WEIGHT ** (k - 1) for k in LM_ORDERS]
    wsum = sum(weights)
    total = 0.0
    import math
    for i, c in enumerate(chars):
        pos = len(PAD) + i
        logp = 0.0
        for k, w in zip(LM_ORDERS, weights):
            hist = stream[pos - k + 1: pos]
            gram = hist + c
            if k == 1:
                denom = totals[1] + LM_SMOOTH_ALPHA * vocab_size
                num = counts[1].get(c, 0) + LM_SMOOTH_ALPHA
            else:
                ctx_count = counts[k - 1].get(hist, 0)
                denom = ctx_count + LM_SMOOTH_ALPHA * vocab_size
                num = counts[k].get(gram, 0) + LM_SMOOTH_ALPHA
            logp += w * math.log2(max(num / denom, 1e-12))
        total += logp / wsum
    return total / len(chars)


def stage_lm(args: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / "lm_word_scores_zh.json"
    if cache.exists() and not args.force:
        log(f"lm cache exists -> {cache} (use --force to rebuild)")
        return 0
    vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab_zh_nm.json")
    words = sorted(set(vocab["core"]) | set(vocab["distractors"]))
    log(f"zh vocab pool: {len(words)} words (core+distractors)")
    texts, stats = _iter_aishell_train_texts()
    log(f"aishell train texts: {len(texts)} ({stats})")
    assert stats["excluded_non_train"] >= 0
    counts, totals, lm_stats = build_zh_lm(texts)
    V = lm_stats["n_chars_vocab"]
    log(f"LM built: {V} char vocab; orders totals {totals}")
    scores = {w: round(zh_lm_score_word(counts, totals, w, V), 6)
              for w in words}
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(),
            "source": AISHell_GLOB, "split_filter": "train only",
            "stats": stats, "lm": lm_stats, "orders": list(LM_ORDERS),
            "interp_weight": LM_INTERP_WEIGHT, "smooth_alpha": LM_SMOOTH_ALPHA,
            "n_words_scored": len(words),
            "recipe_parity": "EN ws2_arms char-LM recipe (orders/interp/"
                             "smoothing), CJK alphabet, AISHELL-1 train"}
    (OUT_DIR / "lm_build.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"lm scores cached -> {cache}")
    return 0


# ---------------------------------------------------------------------------
# selection + e2e (shared decode helper)
# ---------------------------------------------------------------------------

def _decode_zh(asr, waves, lists, weights, beta, tag, seed, n_bias,
               set_name, no_cache=False) -> list | None:
    """Harness-convention decode cache for the LM arm (zh).

    Mirrors ``run_v2_zh._hyps`` exactly (language="zh", tokenize_fn=
    zh_lang.tokenize_zh, bare_only=True) plus ``word_weights_per_item``
    (the EN LM arm's weighted-boost path). Returns None when every list
    is empty (caller falls back to the first-pass hypotheses, harness
    convention: empty injection == unbiased first pass).
    """
    import zh_lang
    cache_dir = common.OUT_DIR / "v2_ws3_bilingual" / "cache"
    path = cache_dir / (f"hyps_zhlm_s{seed}_n{n_bias}__{tag}_{set_name}"
                        f"_a{beta:g}.json")
    if path.exists() and not no_cache:
        return json.loads(path.read_text(encoding="utf-8"))
    if not any(lists):
        return None
    hyps, _t = asr.transcribe(waves, lists, alpha_gate=beta, batch_size=8,
                              language="zh", word_weights_per_item=weights,
                              tokenize_fn=zh_lang.tokenize_zh, bare_only=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(hyps, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log(f"decoded {len(waves)} {set_name} items beta={beta} N={n_bias}")
    return hyps


def _zh_ctx(args: argparse.Namespace) -> dict:
    import run_v2_zh
    ctx = run_v2_zh.build_ctx_zh(args, need_model=False, need_asr=True)
    ctx["alpha_gate"] = args.alpha_gate or 4.0
    return ctx


def stage_select(args: argparse.Namespace) -> int:
    import run_v2_zh
    import zh_lang
    ctx = _zh_ctx(args)
    asr, vocab, tag = ctx["asr"], ctx["vocab"], ctx["tag"]
    lm_scores = json.loads((OUT_DIR / "lm_word_scores_zh.json").read_text(
        encoding="utf-8"))
    pos_items = ctx["pos_items"][:SELECT_N_POS]
    anti_items = ctx["anti_items"][:SELECT_N_ANTI]
    pos_waves = ctx["pos_waves"][:SELECT_N_POS]
    anti_waves = ctx["anti_waves"][:SELECT_N_ANTI]
    pos_refs = ctx["pos_refs"][:SELECT_N_POS]
    pos_spans = ctx["pos_spans"][:SELECT_N_POS]
    anti_refs = ctx["anti_refs"][:SELECT_N_ANTI]
    bias_pos = run_v2_zh.build_bias_lists_zh(pos_items, vocab, SELECT_N_BIAS,
                                             seed=SELECT_SEED)
    bias_anti = run_v2_zh.build_bias_lists_zh(anti_items, vocab,
                                              SELECT_N_BIAS,
                                              seed=SELECT_SEED + 1)
    hyps_pos0 = run_v2_zh.first_pass_hypotheses_zh(
        asr, pos_waves, f"b0_pos_n{SELECT_N_POS}__{tag}")
    hyps_anti0 = run_v2_zh.first_pass_hypotheses_zh(
        asr, anti_waves, f"b0_anti_n{SELECT_N_ANTI}__{tag}")
    log(f"select subset: {SELECT_N_POS} pos / {SELECT_N_ANTI} anti, "
        f"n_bias={SELECT_N_BIAS}, grid={BETA_GRID}")

    results: dict = {"meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_pos": SELECT_N_POS, "n_anti": SELECT_N_ANTI,
        "n_bias": SELECT_N_BIAS, "seed": SELECT_SEED,
        "grid": list(BETA_GRID),
        "criterion": "hotword_f1 - anti_false_accept (tie-break f1) -- "
                     "anti-inclusive subset (audit §2.1(b))",
    }, "by_beta": []}
    best = None
    for beta in BETA_GRID:
        ww_pos = [ws2.lm_rel_weights(bl, lm_scores) for bl in bias_pos]
        ww_anti = [ws2.lm_rel_weights(bl, lm_scores) for bl in bias_anti]
        hp = _decode_zh(asr, pos_waves, bias_pos, ww_pos, beta, tag,
                        args.seeds[0], SELECT_N_BIAS, "pos", args.no_cache)
        ha = _decode_zh(asr, anti_waves, bias_anti, ww_anti, beta, tag,
                        args.seeds[0], SELECT_N_BIAS, "anti", args.no_cache)
        hp = hp if hp is not None else hyps_pos0
        ha = ha if ha is not None else hyps_anti0
        m_pos = run_v2_zh.evaluate_block_zh(
            "grid", pos_refs, pos_spans, hp, pos_items, bias_pos, None,
            [], [], [], [], None)
        m_anti = run_v2_zh.evaluate_block_zh(
            "grid", [], [], [], [], [], None, anti_refs, ha, anti_items,
            bias_anti, None)
        key = (m_pos["hotword_f1"] - m_anti["anti_false_accept"],
               m_pos["hotword_f1"])
        row = {"beta": beta, "f1": m_pos["hotword_f1"],
               "recall": m_pos["hotword_recall"],
               "anti_fa": m_anti["anti_false_accept"],
               "criterion": round(key[0], 6)}
        results["by_beta"].append(row)
        log(f"beta={beta}: F1={row['f1']} recall={row['recall']} "
            f"anti_fa={row['anti_fa']}")
        if best is None or key > best[0]:
            best = (key, beta)
    results["selected_beta"] = float(best[1])
    results["selected_at_grid_boundary"] = bool(best[1] == max(BETA_GRID))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "select.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    import csv
    with open(OUT_DIR / "beta_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results["by_beta"][0].keys()))
        w.writeheader()
        w.writerows(results["by_beta"])
    log(f"selected beta={best[1]} (boundary={results['selected_at_grid_boundary']})")
    return 0


def stage_e2e(args: argparse.Namespace) -> int:
    import run_v2_zh
    ctx = _zh_ctx(args)
    asr, vocab, tag = ctx["asr"], ctx["vocab"], ctx["tag"]
    lm_scores = json.loads((OUT_DIR / "lm_word_scores_zh.json").read_text(
        encoding="utf-8"))
    sel = json.loads((OUT_DIR / "select.json").read_text(encoding="utf-8"))
    betas = sorted({float(sel["selected_beta"]), MAGNITUDE_MATCH_BETA})
    seed = args.seeds[0]
    n_sweep = [int(x) for x in args.n_sweep.split(",")]
    results: dict = {"meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "n_sweep": n_sweep, "betas": betas,
        "magnitude_match_beta": MAGNITUDE_MATCH_BETA,
        "protocol": "full zh harness sets (400 pos/300 anti), "
                    "evaluate_block_zh, harness bias-list protocol",
    }, "by_n": {}}
    for n_bias in n_sweep:
        k_pos, k_anti = run_v2_zh.subset_for(
            n_bias, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
        pos_w, anti_w = ctx["pos_waves"][:k_pos], ctx["anti_waves"][:k_anti]
        pos_items, anti_items = ctx["pos_items"][:k_pos], ctx["anti_items"][:k_anti]
        pos_refs, pos_spans = ctx["pos_refs"][:k_pos], ctx["pos_spans"][:k_pos]
        anti_refs = ctx["anti_refs"][:k_anti]
        bias_pos, bias_anti, _nm = run_v2_zh.bias_lists_for_zh(
            seed, n_bias, ctx)
        bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
        hyps_pos0 = run_v2_zh.first_pass_hypotheses_zh(
            asr, pos_w, f"b0_pos_n{k_pos}__{tag}")
        hyps_anti0 = run_v2_zh.first_pass_hypotheses_zh(
            asr, anti_w, f"b0_anti_n{k_anti}__{tag}")
        block: dict = {}
        for beta in betas:
            ww_pos = [ws2.lm_rel_weights(bl, lm_scores) for bl in bias_pos]
            ww_anti = [ws2.lm_rel_weights(bl, lm_scores) for bl in bias_anti]
            hp = _decode_zh(asr, pos_w, bias_pos, ww_pos, beta, tag, seed,
                            n_bias, "pos", args.no_cache)
            ha = _decode_zh(asr, anti_w, bias_anti, ww_anti, beta, tag, seed,
                            n_bias, "anti", args.no_cache)
            hp = hp if hp is not None else hyps_pos0
            ha = ha if ha is not None else hyps_anti0
            b = run_v2_zh.evaluate_block_zh(
                f"lm_shallow_fusion_zh_b{beta:g}", pos_refs, pos_spans, hp,
                pos_items, bias_pos, None, anti_refs, ha, anti_items,
                bias_anti, None)
            block[f"beta_{beta:g}"] = {k: v for k, v in b.items()
                                       if k != "per_item"}
            log(f"e2e N={n_bias} beta={beta}: recall={b['hotword_recall']} "
                f"anti_fa={b['anti_false_accept']} f1={b['hotword_f1']}")
        results["by_n"][str(n_bias)] = block
    # comparison vs recorded zh arms
    cmp_path = (common.OUT_DIR / "v2_ws3_bilingual" /
                f"v2zh_results_s{seed}__{tag}.json")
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
    (OUT_DIR / "e2e.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    _render_summary(results, sel)
    return 0


def _render_summary(e2e: dict, sel: dict) -> None:
    lines = ["# WS2 LM-arm zh parity (C2.4) + beta sensitivity (C2.1 zh side)",
             "", "## Beta selection (anti-inclusive subset "
             f"{SELECT_N_POS}/{SELECT_N_ANTI} @ n_bias={SELECT_N_BIAS})",
             "", "| beta | F1 | recall | anti_fa | criterion |",
             "|---|---|---|---|---|"]
    for r in sel["by_beta"]:
        lines.append(f"| {r['beta']:g} | {r['f1']} | {r['recall']} | "
                     f"{r['anti_fa']} | {r['criterion']} |")
    lines.append(f"\nselected beta = {sel['selected_beta']:g} "
                 f"(grid boundary: {sel['selected_at_grid_boundary']})")
    lines.append("\n## Full-set e2e (zh harness protocol)\n")
    lines.append("| N | beta | recall | F1 | anti_fa | b_cer | u_cer | "
                 "overall_cer |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for n_s, block in e2e["by_n"].items():
        for bkey, b in block.items():
            lines.append(f"| {n_s} | {bkey} | {b.get('hotword_recall')} | "
                         f"{b.get('hotword_f1')} | "
                         f"{b.get('anti_false_accept')} | {b.get('b_cer')} | "
                         f"{b.get('u_cer')} | {b.get('overall_cer')} |")
    comp = e2e.get("comparison_recorded_arms", {})
    if comp:
        lines.append("\n## Comparison vs recorded zh arms (same seed)\n")
        lines.append("| N | arm | recall | F1 | anti_fa |")
        lines.append("|---|---|---|---|---|")
        for n_s, arms in comp.items():
            for arm, m in arms.items():
                lines.append(f"| {n_s} | {arm} | {m.get('hotword_recall')} | "
                             f"{m.get('hotword_f1')} | "
                             f"{m.get('anti_false_accept')} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
    log(f"summary -> {OUT_DIR / 'summary.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all",
                    choices=("lm", "select", "e2e", "all"))
    ap.add_argument("--seeds", default="20261221")
    ap.add_argument("--n-sweep", default="0,100")
    ap.add_argument("--alpha-gate", type=float, default=None)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--limit-pos", type=int, default=None)
    ap.add_argument("--limit-anti", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",")]
    args.tag = getattr(args, "tag", None) or "v2zh"
    if args.stage in ("lm", "all"):
        stage_lm(args)
    if args.stage in ("select", "all"):
        stage_select(args)
    if args.stage in ("e2e", "all"):
        stage_e2e(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())