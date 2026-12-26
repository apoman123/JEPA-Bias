"""TCPGen tree-constrained biasing -- EN-track runner (faithful port).

Arm: ``tcpogen_en`` -- the tree-constrained contextual-biasing baseline for
the unified-harness main table (replaces the infeasible Meta "Trie deep
biasing" arm; see docs/BASELINE_FAITHFULNESS_AUDIT.md).

Method + citations: Sun, Zheng, Zhang & Woodland, "Can Contextual Biasing
Remain Effective with Whisper and GPT-2?", arXiv:2306.01942 (2023);
official code github.com/BriansIDP/WhisperBiasing. Mechanism, paper
sections, and ALL harness deviations (D1-D10) are documented in
``experiments/tcpogen_arms.py`` (module docstring). Summary: a trie over
the case-doubled hotword list + a pointer-generator head on the FROZEN
Whisper-large-v3 final decoder hidden states; Eq.(3) interpolation of the
model distribution with the trie-restricted pointer distribution, gated by
a learned per-step P_gen (Eq.(5), sigmoid, no-GPT branch). Whisper is
never modified; only the ~0.66M-parameter TCPGen head is trained
(paper §3.2). GPT-2 rescoring (Eq.(6)) is excluded -- optional add-on,
commented out in the repo's own decoding.sh, and the harness is
single-pass greedy for every arm.

Training (stage ``train``, GPU one-shot): the paper's own recipe on the
paper's own corpus -- arrow ``train.100`` (LibriSpeech train-clean-100,
28,539 utts) joined 1:1 with the repo's error-based bias lists
(``experiments/data/tcpogen/train_clean_100_error.json``) + the
``rareword_error.txt`` distractor pool, hyperparameters = train_large.sh
verbatim (lr 5e-4, batch 8, accumgrad 10, 30 epochs, decay_pct 0.2,
warmup 0.0, Adam, attndim 256, Bdrop 0.1, maxKBlen 100, dropentry 0.3,
seed 123). Deviations D7a-c in tcpogen_arms.py.

Evaluation (stage ``e2e``, GPU): the unified harness protocol -- identical
seeded bias lists (run_v2_core.bias_lists_for), identical subsets
(v2.subset_for), identical frozen backbone / greedy decode / evaluate_block
metrics as every other arm (ws2 condition-matching discipline). N sweep
{0, 100, 500, 1000, 2000}; seeds 20261221-22-23.

Result files (seed-scoped, merge-safe, ws2 convention):
    outputs/experiments/tcpogen_en/tcpogen_results_s{seed}__tcpogen.json
Hypothesis disk cache: outputs/experiments/tcpogen_en/cache/.
Checkpoint:        outputs/experiments/tcpogen_en/tcpogen_module.pt
                   (+ snapshots/snapshot.ep.N.pt, train_log.json).

GPU policy: heavy stages run on GPU1 under the parent orchestrator
(CUDA_VISIBLE_DEVICES=1). Exact commands:
    # pipeline validation (~10-20 min; 1 epoch / 64 utts / 8+8 items):
    ssh apoman@192.168.39.171 'cd ~/JEPA-Bias && CUDA_VISIBLE_DEVICES=1 \
      .venv-gpu/bin/python experiments/run_tcpogen_en.py --stage smoke'
    # one-shot training (~15-30 GPU-h estimated; 30 epochs x 3,568 batches):
    ssh apoman@192.168.39.171 'cd ~/JEPA-Bias && CUDA_VISIBLE_DEVICES=1 \
      nohup .venv-gpu/bin/python experiments/run_tcpogen_en.py --stage train \
      > outputs/experiments/tcpogen_en/train.log 2>&1 & echo $!'
    # e2e (one seed per process is parallel-safe; caches make reruns cheap):
    ssh apoman@192.168.39.171 'cd ~/JEPA-Bias && CUDA_VISIBLE_DEVICES=1 \
      .venv-gpu/bin/python experiments/run_tcpogen_en.py --stage e2e \
      --seeds 20261221'   # ... 20261222, 20261223
    # tables (CPU):
    ssh apoman@192.168.39.171 'cd ~/JEPA-Bias && \
      .venv-gpu/bin/python experiments/run_tcpogen_en.py --stage analyze'

Expected numbers (NO fabrication -- references vs expectations):
  * Paper reference (paper protocol: NATURAL LibriSpeech test sets,
    openai-whisper large, beam 50, 1000-word rare lists -- NOT comparable
    to harness numbers): Table 1 "Whisper large + TCPGen" (no GPT-2):
    test-clean WER 4.0 -> 3.4, R-WER 10.4 -> 8.3; test-other WER 6.7 ->
    6.3, R-WER 20.0 -> 16.3 (~18-20% relative R-WER reduction).
  * Harness expectations (qualitative, pending the GPU runs): recall lift
    over no_gate at moderate N on the TTS-inserted e2e_pos sets (the
    hotword is acoustically present, so the pointer gate should fire);
    TCPGen is UNGATED (learned per-step P_gen, no FPR calibration) ->
    anti_false_accept / B-WER expected to rise with N like the other
    ungated biasing arms (cf. the audit's over-biasing signature for
    lm_shallow_fusion: anti_FA 0.01 -> 0.05 from N=500 -> 2000). The
    tree constraint + learned P_gen should give better precision than a
    uniform boost at large N -- that contrast with JEPA-Bias's calibrated
    gate is the paper-relevant point of this arm. N=0: pos lists are
    [true_word] under the harness protocol (1-word trie); anti lists are
    empty -> first-pass shortcut (ws2 convention; Eq.(3) reduction makes
    the empty-trie decode identical -- unit-tested).
  * Training wall-time estimate: ~107k batch-steps x ~0.5-1.0 s (frozen
    fp16 large-v3 teacher-forced forward + TCPGen loop) ~= 15-30 GPU-h on
    GPU1. The smoke stage calibrates the real per-step time.

ZH track: n/a -- TCPGen is Whisper-specific (GPT-2-BPE wordpiece trie over
the decoder embedding table); FireRedASR-LLM-L has a different tokenizer /
embedding space. Marked N/A on the ZH side of the main table per the
track-grouping decision (docs/V2_2_PIVOT_EXPERIMENT_PLAN.md).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, OUT_DIR, REPO_ROOT, get_device, log, read_json, \
    write_json

import tcpogen_arms as tc

SEEDS = (20261221, 20261222, 20261223)
N_SWEEP = (0, 100, 500, 1000, 2000)
ARM = tc.ARM
TAG = tc.TAG
OUT_ROOT = OUT_DIR / "tcpogen_en"
_SMOKE = False

ARMS_ORDER = ("no_gate", "always_boost", "car_word_gate", "car_utt_gate",
              "jepa_word_gate", "jepa_utt_gate", "lm_shallow_fusion",
              "ctc_ws_gate", "dvpa_conf_gate", ARM)


def out_dir() -> Path:
    base = OUT_ROOT / "smoke" if _SMOKE else OUT_ROOT
    base.mkdir(parents=True, exist_ok=True)
    return base


def cache_dir() -> Path:
    d = out_dir() / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_path() -> Path:
    return out_dir() / "tcpogen_module.pt"


def results_path(seed: int) -> Path:
    return out_dir() / f"{TAG}_results_s{seed}__{TAG}.json"


def resolve(p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else REPO_ROOT / pp


def load_asr(device):
    """Load the frozen Whisper-large-v3 backbone (afgbias_en precedent)."""
    from whisper_asr import WhisperASR
    model_dir = Path(os.environ.get(
        "JEPA_WHISPER_DIR", str(REPO_ROOT / "models" / "whisper-large-v3")))
    return WhisperASR(model_dir, device=device)


def _merge_results(path: Path, seed: int, n_bias: int, block: dict,
                   meta_extra: dict) -> None:
    """Merge one (seed, N) block into the seed-scoped results file."""
    if path.exists():
        blob = read_json(path)
    else:
        blob = {"meta": {"seed": seed, "model": "whisper-large-v3 (frozen)",
                         "paper": "arXiv:2306.01942 (TCPGen)",
                         "code": "BriansIDP/WhisperBiasing (official)",
                         "n_sweep": []},
                "seed_results": {}}
    blob["meta"].update(meta_extra)
    blob["meta"]["n_sweep"] = sorted(set(blob["meta"].get("n_sweep", []))
                                     | {n_bias})
    blob["seed_results"][str(n_bias)] = {
        **blob["seed_results"].get(str(n_bias), {}), ARM: block}
    write_json(path, blob)


# ---------------------------------------------------------------------------
# Stage: train (GPU one-shot; paper recipe on the paper's corpus)
# ---------------------------------------------------------------------------

def stage_train(args) -> int:
    device, gpu_name = get_device()
    log(f"[tcpogen] train on {gpu_name} ({device})")
    asr = load_asr(device)
    cfg = tc.TCPGenConfig(
        seed=args.seed,
        nepochs=args.epochs if args.epochs else 30,
        batch_size=args.batch,
        accumgrad=args.accumgrad if args.accumgrad else 10,
        limit_train=args.limit_train,
        arrow_dir=str(resolve("data/hf/librispeech_rare5k")),
        error_json=str(resolve(
            "experiments/data/tcpogen/train_clean_100_error.json")),
        pool_txt=str(resolve("experiments/data/tcpogen/rareword_error.txt")),
    )
    if _SMOKE:
        # Smoke-only deviation: accumgrad 2 so optimizer steps actually fire
        # within 8 batches (full recipe keeps 10).
        cfg.accumgrad = 2
        cfg.log_interval = 4
    records = tc.load_train_records(Path(cfg.arrow_dir),
                                    Path(cfg.error_json), cfg.limit_train)
    log(f"[tcpogen] train records: {len(records)} "
        f"(epochs={cfg.nepochs}, batches/epoch="
        f"{-(-len(records) // cfg.batch_size)})")
    res = tc.train_tcpogen(asr.model, asr.processor,
                           asr.processor.tokenizer, records, cfg,
                           torch.device(device), log=log,
                           snapshot_dir=out_dir() / "snapshots")
    meta = {"lang": "en", "method": ARM, "seed": cfg.seed,
            "n_records": len(records), "epochs": cfg.nepochs,
            "backbone": "whisper-large-v3 (frozen, fp16)",
            "paper": "arXiv:2306.01942 (TCPGen, Sun et al. 2023)",
            "code": "BriansIDP/WhisperBiasing (official, MIT)",
            "recipe": "train_large.sh verbatim (D7)",
            "deviations": "experiments/tcpogen_arms.py docstring D1-D10"}
    tc.save_checkpoint(ckpt_path(), res["module"], cfg, meta)
    write_json(out_dir() / "train_log.json",
               {"cfg": asdict(cfg), "history": res["history"],
                "meta": meta})
    log(f"[tcpogen] train done in {res['elapsed_s']}s -> {ckpt_path()}")
    return 0


# ---------------------------------------------------------------------------
# Stage: e2e (GPU; unified-harness protocol, ws2 condition matching)
# ---------------------------------------------------------------------------

def _hyps_cached(asr, module, tokenizer, seed: int, n_bias: int,
                 set_name: str, waves: list, lists: list, device,
                 no_cache: bool) -> list:
    """Decode one (seed, N, set) with a disk cache; empty lists -> first pass.

    Empty-injection shortcut mirrors ws2's _hyps_cached: an all-empty bias
    list means the TCPGen trie is empty and Eq.(3) reduces exactly to the
    model distribution (unit-tested), so the unbiased first pass is reused.
    """
    import run_pivot_e2e as rpe
    path = cache_dir() / f"hyps_{TAG}_s{seed}_n{n_bias}__{set_name}.json"
    if path.exists() and not no_cache:
        return read_json(path)
    if not any(lists):
        hyps = rpe.first_pass_hypotheses(
            asr, waves, f"b0_{set_name}_n{len(waves)}__v2")
    else:
        hyps, wall, diag = tc.transcribe_tcpogen(
            asr.model, asr.processor, tokenizer, waves, lists, module,
            device=device)
        if diag["mismatch_batches"]:
            log(f"[tcpogen] WARNING hook/processor mismatch: {diag}")
        log(f"[tcpogen] hyps {set_name} s{seed} n{n_bias} ({wall:.0f}s)")
    write_json(path, hyps)
    return hyps


def stage_e2e(args) -> int:
    import run_v2_core as v2
    import run_pivot_e2e as rpe
    device, gpu_name = get_device()
    log(f"[tcpogen] e2e on {gpu_name} ({device})")
    ctx = v2.build_ctx(args, need_model=False, need_asr=True)
    asr = ctx["asr"]
    tokenizer = asr.processor.tokenizer
    cfg, module, meta = tc.load_checkpoint(
        ckpt_path(), torch.device(device),
        nvocab=int(asr.model.config.vocab_size),
        word_start_fn=tc._make_word_start_fn(tokenizer))
    log(f"[tcpogen] module loaded (train seed {cfg.seed}, "
        f"{meta.get('n_records', '?')} records)")
    dev = torch.device(device)
    for seed in args.seeds:
        path = results_path(seed)
        for n_bias in args.n_sweep:
            k_pos, k_anti = v2.subset_for(n_bias, len(ctx["pos_waves"]),
                                          len(ctx["anti_waves"]))
            pos_w, anti_w = ctx["pos_waves"][:k_pos], ctx["anti_waves"][:k_anti]
            pos_items, anti_items = ctx["pos_items"][:k_pos], \
                ctx["anti_items"][:k_anti]
            pos_refs, anti_refs = ctx["pos_refs"][:k_pos], \
                ctx["anti_refs"][:k_anti]
            bias_pos, bias_anti, _nm = v2.bias_lists_for(seed, n_bias, ctx)
            bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
            hyps_pos = _hyps_cached(asr, module, tokenizer, seed, n_bias,
                                    "pos", pos_w, bias_pos, dev,
                                    args.no_cache)
            hyps_anti = _hyps_cached(asr, module, tokenizer, seed, n_bias,
                                     "anti", anti_w, bias_anti, dev,
                                     args.no_cache)
            # Ungated arm (ws2 lm_shallow_fusion convention): the FULL list
            # enters the trie; P_gen is a learned per-step interpolation
            # weight, not a word-level gate -> injection lists = None.
            block = rpe.evaluate_block(ARM, pos_refs, hyps_pos, pos_items,
                                       bias_pos, None, anti_refs, hyps_anti,
                                       anti_items, bias_anti, None)
            _merge_results(path, seed, n_bias, block,
                           {"train_seed": cfg.seed,
                            "checkpoint": str(ckpt_path())})
            log(f"[tcpogen] e2e s{seed} n{n_bias}: "
                f"recall={block.get('hotword_recall'):.3f} "
                f"fa={block.get('anti_false_accept'):.3f} "
                f"(wer={block.get('overall_wer'):.3f})")
    return 0


# ---------------------------------------------------------------------------
# Stage: analyze (CPU; merge v2 + ws2 + tcpogen per seed/N)
# ---------------------------------------------------------------------------

def stage_analyze(args) -> int:
    out = out_dir()
    sources = [OUT_DIR / "v2_core", OUT_DIR / "ws2", out]
    names = [f"v2_results_s{{seed}}__v2.json",
             f"ws2_results_s{{seed}}__ws2.json",
             f"{TAG}_results_s{{seed}}__{TAG}.json"]
    rows = []
    for seed in args.seeds:
        blobs = []
        for d, nm in zip(sources, names):
            p = d / nm.format(seed=seed)
            blobs.append(read_json(p) if p.exists() else {"seed_results": {}})
        ns = sorted({int(k) for b in blobs for k in b.get("seed_results", {})})
        for n in ns:
            for arm in ARMS_ORDER:
                blk = None
                for b in blobs:
                    blk = (b.get("seed_results", {}).get(str(n), {})
                           or {}).get(arm)
                    if blk:
                        break
                if not blk:
                    continue
                rows.append({"seed": seed, "n": n, "arm": arm,
                             **{k: blk.get(k) for k in (
                                 "hotword_recall", "hotword_f1",
                                 "anti_false_accept", "overall_wer",
                                 "b_wer", "u_wer")}})
    if not rows:
        log("[tcpogen] analyze: no results yet")
        return 1
    summary: dict = {}
    for r in rows:
        summary.setdefault((r["n"], r["arm"]), []).append(r)
    cols = ["hotword_recall", "hotword_f1", "anti_false_accept",
            "overall_wer", "b_wer", "u_wer"]
    with open(out / "comparison_tcpogen_en.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["n", "arm"] + cols + ["n_seeds"])
        for (n, arm), rs in sorted(summary.items()):
            row = [n, arm]
            for c in cols:
                vals = [r[c] for r in rs if isinstance(r.get(c), (int, float))]
                row.append(f"{np.mean(vals):.3f}±{np.std(vals):.3f}"
                           if vals else "")
            row.append(len(rs))
            wcsv.writerow(row)
    lines = ["# TCPGen (faithful port) vs JEPA-Bias arms -- EN track", "",
             "| N | arm | recall | F1 | anti-FA | WER | b | u |",
             "|---|-----|--------|----|---------|-----|---|---|"]
    for (n, arm), rs in sorted(summary.items()):
        def m(c):
            vals = [r[c] for r in rs if isinstance(r.get(c), (int, float))]
            return f"{np.mean(vals):.3f}" if vals else "--"
        lines.append(f"| {n} | {arm} | {m('hotword_recall')} "
                     f"| {m('hotword_f1')} | {m('anti_false_accept')} "
                     f"| {m('overall_wer')} | {m('b_wer')} | {m('u_wer')} |")
    (out / "comparison_tcpogen_en.md").write_text("\n".join(lines) + "\n")
    log(f"[tcpogen] analyze: wrote comparison_tcpogen_en.md/.csv "
        f"({len(rows)} rows)")
    return 0


# ---------------------------------------------------------------------------
# Stage: smoke (tiny pipeline validation)
# ---------------------------------------------------------------------------

def stage_smoke(args) -> int:
    global _SMOKE
    _SMOKE = True
    args.limit_train = args.limit_train or 64
    args.epochs = args.epochs or 1
    args.accumgrad = args.accumgrad or 2   # smoke-only (see stage_train)
    args.limit_pos = args.limit_pos or 8
    args.limit_anti = args.limit_anti or 8
    args.seeds = (SEEDS[0],)
    args.n_sweep = (100,)
    args.no_cache = True
    for st in (stage_train, stage_e2e):
        rc = st(args)
        if rc != 0:
            return rc
    log("[smoke] OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="all",
                    choices=("train", "e2e", "analyze", "smoke", "all"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n-sweep", nargs="+", type=int, default=None)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-pos", type=int, default=0)
    ap.add_argument("--limit-anti", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accumgrad", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123,
                    help="TCPGen training seed (repo train.py default)")
    ap.add_argument("--no-cache", action="store_true")
    # build_ctx compatibility (unused by this arm; verifier checkpoint):
    ap.add_argument("--checkpoint-dir", type=str, default=None)
    ap.add_argument("--tag", type=str, default="v2")
    args = ap.parse_args()
    if args.n_sweep is None:
        args.n_sweep = list(N_SWEEP)
    if args.stage == "all":
        for st in (stage_train, stage_e2e, stage_analyze):
            rc = st(args)
            if rc != 0:
                return rc
        return 0
    if args.stage == "smoke":
        return stage_smoke(args)
    fn = {"train": stage_train, "e2e": stage_e2e,
          "analyze": stage_analyze}[args.stage]
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())