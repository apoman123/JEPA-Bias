# ZH policy sweep — STOPPED at sanity (alpha=4.0 sanity point is not the F.1b alpha=1.0 point)

Date: 2026-12-29. Script: `experiments/run_zh_policy_sweep.py`.
Artifact: `outputs/experiments/wsb_zh/f1_zh_policy_sweep.json`
(`status: STOP_sanity`, `grid: []`, `best_point: null`, `win_achieved: false`,
wall-clock 230.5 s, exit 2). Only the sanity point was decoded; the
remaining 9 grid points were withheld per the pre-declared STOP rule.
No numbers were fabricated and no grid was run past a failed sanity gate.

## Patches made before running

1. **Sanity cache path.** `decode_set` now routes the sanity point
   (`full_list`, FPR 0.01, alpha 4.0) through the glue runner's
   `W.cache_path_for('jepa_utt_gate', 4.0, seed, 100, set_name, BATCH,
   n_rows)` (verified signature: `arm, alpha, seed, n, set_name, batch,
   n_rows`) and writes misses in glue provenance format (`arm`, not
   `policy`) into `W.CACHE_DIR`. Only alpha=1.0 `jepa_utt_gate` decodes
   pre-existed, so all 6 alpha=4.0 files were cache misses and were
   decoded fresh; `all_hit` was therefore dropped from the sanity `ok`
   condition. The reproduction check (recall/CER within 0.001 of
   0.1567/0.2635) was kept as the sole gate.
2. **Win criterion vs AFG.** `win_achieved` is now any grid point with
   recall > 0.1733 AND F1 > 0.1728 AND precision > 0.1725 AND
   false_accept < 0.0067 AND CER < 0.2683. Every result carries an
   `afg_verdict` (per-metric win/loss + overall). Best point = highest
   recall among AFG wins, else highest recall overall.
3. **Signature / threshold audit.** `W.load_e2e_scores(seed, n, set)`,
   `W.evaluate_blocks(pos_refs, pos_hyps, pos_items, bias_pos, anti_refs,
   anti_hyps, bias_anti)`, `W.harness_refs()` (7-tuple), `W.gate_ctx()`,
   `W.chunk_processor(bb, inj, alpha)`, and
   `W.load_decode_cache(path, n_rows, rep, alpha, batch)` all match the
   script's calls. `compute_gate_thresholds_zh(..., ns=(0, 100))` matches
   the glue eval's `_utt_ns_for((100,))`. One real mismatch found:
   `W.gate_ctx()` omits `ckpt_dir`, which since ef98d8b (tag-keyed cal
   caches) makes threshold resolution look for `__v2zh__unknown` caches.
   The sweep now builds `gate_ctx_zh()` with
   `ckpt_dir=outputs/experiments/verifier_zh_p1` and, when the tagged
   cal/hybrid blobs are absent but the Dec-23 legacy (untagged) blobs
   exist, copies them verbatim stamping only `tag`/`checkpoint`
   provenance (scores unchanged, no rescoring). Preflight now also
   checks `fireredasr` importability (run with
   `PYTHONPATH=/home/apoman/FireRedASR`) and cal-cache presence.

## Sanity result (full_list, FPR 0.01, alpha 4.0, N=100, seeds 20261221-23)

| seed | recall | F1 | precision | anti-FA | CER |
|---|---|---|---|---|---|
| 20261221 | 0.2025 | 0.2010 | 0.2006 | 0.0033 | 0.2737 |
| 20261222 | 0.2025 | 0.2017 | 0.2013 | 0.0033 | 0.2710 |
| 20261223 | 0.2050 | 0.2050 | 0.2050 | 0.0033 | 0.2727 |
| **mean** | **0.2033** | **0.2026** | **0.2023** | **0.0033** | **0.2725** |

F.1b target: recall 0.1567, CER 0.2635 (tolerance 0.001) — **not
reproduced** (recall off by +0.0466, CER off by +0.0090). Root cause:
the F.1b `jepa_utt_gate` summary numbers (0.1567/0.2635) come from the
glue runner's primary alpha = **1.0**, not 4.0. The gate/threshold is
identical (all FPRs {0.01, 0.02, 0.05} resolve to utt threshold 1.0 at
N=100, rank fallback), so the difference is purely the boost magnitude:
alpha 4.0 decodes materially more hotwords (recall 0.2033) at a higher
CER (0.2725). Against the AFG reference this sanity point would be
recall/F1/precision/FA wins but a CER loss (0.2725 > 0.2683), i.e. not
an AFG win.

## Consequence

Because the sanity point as specified (alpha 4.0 vs an alpha-1.0
reference) cannot reproduce, the sweep STOPped before the other 9
points. Fixing this requires re-declaring the sanity reference (e.g.
sanity at alpha 1.0 against the cached glue decodes, or an alpha-4.0
reference measured independently) — that is a protocol decision, not a
script bug, and was not unilaterally changed here. The alpha=4.0
sanity decodes are now cached under `outputs/experiments/wsb_zh/cache/`
(`dec_wsb_jepa_utt_gate_a4_...`), so a re-declared run reuses them.

## To run for real (after sanity re-declaration)

```
PYTHONPATH=/home/apoman/FireRedASR CUDA_VISIBLE_DEVICES=1 \
  ~/JEPA-Bias/.venv-gpu/bin/python experiments/run_zh_policy_sweep.py
```

Exit 2 = STOP (preflight or sanity); exit 0 = full grid written to the
artifact. Committed locally only; no push.
