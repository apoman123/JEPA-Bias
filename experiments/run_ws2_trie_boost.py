"""WS-C C2.2: prefix-trie-constrained boosting variants (EN) + Le-2021 trie
analog comparison.

Audit §2.1(d): "Strongest form: prefix-trie-constrained boosting on the
Whisper logits processor (track per-item generated prefix; feasible,
moderate effort) as a ``lm_boost_constrained`` variant arm." The mechanism
(src/jepa_bias/integration/trie_boost.py) is the decode-time logits analog
of the Le-2021 trie query (h_start/h_continue activation vectors, Le et
al. IS 2021 arXiv:2104.02194): ENTRY boosts a word's first token(s)
unconditionally (both bare and space-prefixed BPE variants); CONTINUATION
boosts token j>=1 only when the generated tail matches the word's first j
tokens -- rare subword ids cannot be sampled mid-sentence unless the word
actually started (the Harding23/TurboBias FA-suppression mechanism; the
incumbent arm boosts every subword id at every step -- audit deviation
#2, observed anti_FA 0.01 -> 0.05 at N=500 -> 2000).

Le-2021 comparison scope (positioning, NOT numeric parity): their deep
biasing injects a TRAINED projection f_bias of the trie activation into
the RNN-T joiner/NNLM (out of frozen-backbone scope -- documented
deviation); this arm actuates through the same sparse logits fusion as
every harness arm. Their reported numbers are their protocol (see
registry ⚠ marker); the comparison here is mechanism-level + the
is21_deep_bias evaluation-protocol assets (registry C2.5 note).

Runs (EN harness protocol, seed 20261221, magnitude-matched beta=4.0 =
ALPHA_GATE_DEFAULT):
  - trie + LM-prior weights:  N in {100, 500}
  - trie + uniform weights:   N = 100 (isolates the constraint effect
    from LM weighting)
Compared against the recorded arms (ws2_results lm/ctc/dvpa + v2_core
no_gate/always_boost/jepa gates) at the same N.

Standalone runner: NO shared harness file is edited (Agent A's chain is
in flight); decode loop mirrors whisper_asr.transcribe with the trie
processor swapped in. Hypothesis caches under the ws2 cache dir
(``hyps_ws2trie_...`` naming; no collisions).

Run (server): CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python
experiments/run_ws2_trie_boost.py --seeds 20261221
Outputs: outputs/experiments/ws2/trie_boost/{results.json,summary.md};
log logs/planrem_trie.log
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
import run_pivot_e2e as rpe  # noqa: E402
import run_v2_core as v2  # noqa: E402
import ws2_arms as ws2  # noqa: E402
from jepa_bias.integration.trie_boost import (  # noqa: E402
    TrieConstrainedBoost,
    TrieConstrainedLogitsProcessor,
    build_word_sequences,
)

OUT_DIR = common.OUT_DIR / "ws2" / "trie_boost"
WS2_CACHE = common.OUT_DIR / "ws2" / "cache"
MAGNITUDE = v2.ALPHA_GATE_DEFAULT  # 4.0 -- magnitude-matched (audit §2.1(c))
# Magnitude sweep: the constraint's value shows where UNCONSTRAINED boosting
# breaks down -- the incumbent lm arm's anti_fa rises with beta (subset:
# 0.0 @4, 0.017 @8, 0.117 @12, 0.35 @16; full-protocol beta=8: 0.0-0.02).
# If trie-constrained boosting holds anti_fa ~0 at beta=8/12 while
# unconstrained does not, the prefix constraint is doing its job.
MAGNITUDE_SWEEP = ((4.0, "lm_weights"), (8.0, "lm_weights"),
                   (12.0, "lm_weights"))
UNIFORM_VARIANT = (4.0, "uniform")  # constraint-only (no LM weighting)


def log(msg: str) -> None:
    print(f"[trie {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def transcribe_trie(asr, waves: list, bias_lists: list[list[str]],
                    weights: list[dict] | None, magnitude: float,
                    seq_cache: dict, batch_size: int = 8,
                    max_new_tokens: int = 128,
                    language: str = "en") -> tuple[list[list[str]], float]:
    """whisper_asr.transcribe mirror with the trie-constrained processor.

    Per batch chunk: build one TrieConstrainedBoost per row from that
    chunk's bias lists (+weights), wrap in TrieConstrainedLogitsProcessor,
    and generate. Word token sequences are cached across chunks (the
    tokenizer is called once per word per run).
    """
    import torch

    tok = asr.processor.tokenizer
    t0 = time.time()
    hyps: list[list[str]] = []
    for b in range(0, len(waves), batch_size):
        chunk = waves[b:b + batch_size]
        chunk_lists = bias_lists[b:b + len(chunk)]
        chunk_weights = weights[b:b + len(chunk)] if weights else None
        try:
            inputs = asr.processor(
                audio=[np.asarray(w, dtype=np.float32) for w in chunk],
                sampling_rate=16000, padding=True, return_tensors="pt",
            ).to(asr.device)
        except (TypeError, ValueError):
            inputs = asr.processor(
                raw_speech=[np.asarray(w, dtype=np.float32) for w in chunk],
                sampling_rate=16000, padding=True, return_tensors="pt",
            ).to(asr.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(
                asr.model.dtype)
        # per-row tries
        tries = []
        for i, wl in enumerate(chunk_lists):
            words = sorted({w for w in wl if w})
            for w in words:
                if w not in seq_cache:
                    seq_cache[w] = build_word_sequences(tok, [w])[w]
            ws_map = {w: seq_cache[w] for w in words if w in seq_cache}
            ww = chunk_weights[i] if chunk_weights else None
            tries.append(TrieConstrainedBoost(ws_map, ww,
                                              magnitude=magnitude))
        proc = TrieConstrainedLogitsProcessor(tries)
        try:
            generated = asr.model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
                language=language, task="transcribe",
                logits_processor=[proc], return_timestamps=False,
            )
        except TypeError:
            generated = asr.model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
                logits_processor=[proc], return_timestamps=False,
            )
        texts = asr.processor.tokenizer.batch_decode(generated,
                                                     skip_special_tokens=True)
        hyps.extend(tokenize_words(t) for t in texts)
    return hyps, time.time() - t0


def tokenize_words(text: str) -> list[str]:
    """EN hypothesis tokenizer (mirrors whisper_asr default)."""
    import re
    return re.findall(r"[A-Za-z']+", text.lower())


def _trie_hyps_cache(asr, seed, n_bias, set_name, waves, lists, weights,
                     magnitude, variant, seq_cache, no_cache=False,
                     cache_tag=""):
    path = WS2_CACHE / (f"hyps_ws2trie_s{seed}_n{n_bias}__{set_name}"
                        f"_b{magnitude:g}_{variant}{cache_tag}.json")
    if path.exists() and not no_cache:
        return v2.load_json(path)
    hyps, wall = transcribe_trie(asr, waves, lists, weights, magnitude,
                                 seq_cache)
    v2.save_json(path, hyps)
    log(f"decoded {len(waves)} {set_name} items N={n_bias} {variant} "
        f"({wall:.0f}s)")
    return hyps


def main() -> int:
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="20261221")
    ap.add_argument("--n-sweep", default="100,500")
    ap.add_argument("--limit-pos", type=int, default=None)
    ap.add_argument("--limit-anti", type=int, default=None)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--cache-tag", default="",
                    help="suffix for hypothesis cache filenames (smoke/"
                         "subset runs MUST tag to avoid poisoning the "
                         "full-set caches)")
    args = ap.parse_args()
    OUT_DIR = Path(args.out_dir)
    seeds = [int(s) for s in args.seeds.split(",")]
    ns = [int(x) for x in args.n_sweep.split(",")]

    vargs = argparse.Namespace(tag="ws2trie", limit_pos=args.limit_pos,
                               limit_anti=args.limit_anti,
                               checkpoint_dir=args.checkpoint_dir)
    ctx = v2.build_ctx(vargs, need_model=False, need_asr=True)
    asr, vocab, lm = ctx["asr"], ctx["vocab"], ws2.load_or_build_lm_scores()
    seq_cache: dict = {}
    results: dict = {"meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds, "n_sweep": ns, "magnitude": MAGNITUDE,
        "variants": {"lm_weights": "trie + LM-prior relative weights",
                     "uniform": "trie + uniform weight (constraint only)"},
        "mechanism": "prefix-trie-constrained boosting (Le-2021 trie-query "
                     "analog; Harding23/TurboBias prefix constraint); "
                     "greedy decoding only",
    }, "runs": {}}

    for seed in seeds:
        for n_bias in ns:
            k_pos, k_anti = v2.subset_for(n_bias, len(ctx["pos_waves"]),
                                          len(ctx["anti_waves"]))
            pos_w, anti_w = ctx["pos_waves"][:k_pos], ctx["anti_waves"][:k_anti]
            pos_items, anti_items = ctx["pos_items"][:k_pos], ctx["anti_items"][:k_anti]
            pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
            bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n_bias, ctx)
            bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
            hyps_pos0 = rpe.first_pass_hypotheses(asr, pos_w,
                                                  f"b0_pos_n{k_pos}__v2")
            hyps_anti0 = rpe.first_pass_hypotheses(asr, anti_w,
                                                   f"b0_anti_n{k_anti}__v2")
            variants = list(MAGNITUDE_SWEEP)
            if n_bias == ns[0]:
                variants.append(UNIFORM_VARIANT)
            if n_bias != ns[0]:
                # cost control: larger N runs the magnitude-matched point only
                variants = [(MAGNITUDE, "lm_weights")]
            for (magnitude, variant) in variants:
                weights = None
                if variant == "lm_weights":
                    ww_pos = [ws2.lm_rel_weights(bl, lm) for bl in bias_pos]
                    ww_anti = [ws2.lm_rel_weights(bl, lm) for bl in bias_anti]
                    weights = (ww_pos, ww_anti)
                hp = _trie_hyps_cache(asr, seed, n_bias, "pos", pos_w,
                                      bias_pos, weights[0] if weights else None,
                                      magnitude, variant, seq_cache,
                                      args.no_cache, args.cache_tag)
                ha = _trie_hyps_cache(asr, seed, n_bias, "anti", anti_w,
                                      bias_anti, weights[1] if weights else None,
                                      magnitude, variant, seq_cache,
                                      args.no_cache, args.cache_tag)
                if not any(bias_pos):
                    hp = hyps_pos0
                if not any(bias_anti):
                    ha = hyps_anti0
                b = rpe.evaluate_block(f"trie_boost_{variant}_b{magnitude:g}",
                                       pos_refs, hp, pos_items, bias_pos,
                                       None, anti_refs, ha, anti_items,
                                       bias_anti, None)
                key = f"{seed}_{n_bias}_{variant}_b{magnitude:g}"
                results["runs"][key] = {k: v for k, v in b.items()
                                        if k != "per_item"}
                log(f"{key}: recall={b['hotword_recall']} "
                    f"anti_fa={b['anti_false_accept']} f1={b['hotword_f1']} "
                    f"b_wer={b.get('b_wer')}")

    # ---- comparison vs recorded arms --------------------------------------
    comp: dict = {}
    for seed in seeds:
        rec = common.OUT_DIR / "ws2" / f"ws2_results_s{seed}__ws2.json"
        if rec.exists():
            prev = json.loads(rec.read_text())
            for n_s, blk in prev.get("seed_results", {}).items():
                for arm, m in blk.items():
                    comp[f"{seed}_N{n_s}_{arm}"] = {
                        k: v for k, v in m.items()
                        if k in ("hotword_recall", "hotword_f1",
                                 "anti_false_accept", "b_wer", "u_wer",
                                 "overall_wer")}
    v2_glob = sorted((common.OUT_DIR / "v2_core").glob("v2_results_s*__*.json"))
    for path in v2_glob:
        try:
            prev = json.loads(path.read_text())
        except Exception:  # noqa: BLE001
            continue
        for n_s, blk in (prev.get("seed_results") or {}).items():
            if not isinstance(blk, dict):
                continue
            for arm, m in blk.items():
                if not isinstance(m, dict):
                    continue
                if arm in ("no_gate", "always_boost", "jepa_word_gate",
                           "jepa_utt_gate"):
                    comp[f"{path.stem}_N{n_s}_{arm}"] = {
                        k: v for k, v in m.items()
                        if k in ("hotword_recall", "hotword_f1",
                                 "anti_false_accept", "b_wer", "u_wer",
                                 "overall_wer")}
    results["comparison_recorded_arms"] = comp

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=1))

    lines = ["# C2.2 prefix-trie-constrained boosting (EN, magnitude-matched "
             f"beta={MAGNITUDE:g})", ""]
    lines += ["| run | recall | F1 | anti_fa | b_wer | u_wer | overall_wer |",
              "|---|---|---|---|---|---|---|"]
    for key, b in results["runs"].items():
        lines.append(f"| {key} | {b.get('hotword_recall')} | "
                     f"{b.get('hotword_f1')} | {b.get('anti_false_accept')} | "
                     f"{b.get('b_wer')} | {b.get('u_wer')} | "
                     f"{b.get('overall_wer')} |")
    lines += ["", "## Recorded arms (same seed/N where available)", "",
              "| run | recall | F1 | anti_fa | b_wer |",
              "|---|---|---|---|---|"]
    for key, m in sorted(comp.items()):
        lines.append(f"| {key} | {m.get('hotword_recall')} | "
                     f"{m.get('hotword_f1')} | "
                     f"{m.get('anti_false_accept')} | {m.get('b_wer')} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    log(f"done -> {OUT_DIR}")
    print("\n".join(lines[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())