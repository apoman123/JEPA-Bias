# ZH policy sweep — STOPPED at preflight/sanity (host has no GPU1, model, or data)

Date: 2026-12-29. Script: `experiments/run_zh_policy_sweep.py`.
Artifact: `outputs/experiments/wsb_zh/f1_zh_policy_sweep.json` (`status:
STOP_preflight`, `grid: []`, `best_point: null`, `win_achieved: false`).

## What was done

- Wrote the decode-only sweep reusing the WS-B glue runner
  (`experiments/run_wsb_zh_firered.py`): same FireRedASR-LLM-L canonical
  basis (`firered-zh-v1`, rep 3.0, batch 8), same cached backbone-agnostic
  `e2e_scores`, same threshold resolver (`run_v2_zh.compute_gate_thresholds_zh`),
  same shared-boundary ZH eval (`evaluate_blocks` -> `_harness_metrics`:
  recall/F1/precision/anti-FA/macro CER/overall CER; `b_cer`/`u_cer` are
  not produced by this metric block and are reported as `null`).
- Grid: full-list (jepa_utt_gate semantics: utt disc-max >= FPR threshold
  -> full bias list) FPR {0.01, 0.02, 0.05} x alpha {2.0, 4.0} (6) +
  disc top-K {10, 30} x FPR {0.01, 0.02} at alpha 4.0 (4) = 10 points,
  N=100, seeds 20261221-23, mean +- population std. Decode caches are
  policy/FPR/K-tagged under `outputs/experiments/wsb_zh/cache_policy/`.
- Sanity-first ordering: only alpha=4.0 / FPR=0.01 / full-list is decoded,
  and only if it hits the decode cache and reproduces F.1b
  (recall 0.1567, CER 0.2635, means within 0.001) does the rest run.
  Infeasible (rank-fallback / inert-sentinel) thresholds are reported
  as-is, never forced.

## Why it stopped

Attempted on this host with `CUDA_VISIBLE_DEVICES=1` (exit 2, ~2.1 s
wall-clock). Preflight failed on every prerequisite:

- No GPU1 exists here: only GPU 0 (TITAN X, 12 GB); `torch` is CPU-only
  (`torch.cuda.is_available() == False`).
- FireRed model dir missing (`/data/apoman/models/FireRedASR-LLM-L`).
- `experiments/data/inserted_zh/` harness data and `pivot_cal.json` absent.
- All 6 `e2e_scores_zh_s*_n100__v2zh_*.json` gate-score caches absent.

So the sanity point could not be decoded, cache-hit, or checked, and per
the STOP rule no grid point was attempted and no numbers were fabricated.
No `wsb_zh` decode caches exist on this host to hit.

## Verification done

- `py_compile` passes; CPU checks: `grid()` = 10 points with expected ids;
  `injections()` full-list vs top-K-1 behave correctly on firing /
  non-firing items; `aggregate()` returns population std.

## To run for real

On the GPU1 host with data/model/caches present (and the sanity-point
decode caches pre-populated under `cache_policy/`):

```
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/run_zh_policy_sweep.py
```

Exit 2 = STOP (preflight or sanity); exit 0 = full grid written to the
artifact above. No push was made; this work is committed locally only.
