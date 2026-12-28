# FIX — WS-D scaling Wave 1 (code + doc fixes)

Date: 2026-12-28 · Source: `docs/AUDIT_ws_d_scaling.md` · Wave 1 only:
code/doc fixes, **no re-runs** (wsdL1 word/N=0 re-score and the L b1024
probe are Wave 2/3). Local commit only, no push. No plan checkboxes changed.

## F1 — Untagged caches (`experiments/run_v2_zh.py`) — MAJOR

- `cal_single_zh` and `hybrid_zh` cache keys now include tag **and**
  checkpoint stem via `cal_single_cache_name()` / `hybrid_cache_name()`
  (`__{tag}__{checkpoint_dir_stem}`); `compute_gate_thresholds_zh` uses the
  same builders. New blobs embed `tag` + `checkpoint` provenance fields.
- `_verify_cache_provenance()`: on cache hit, a present-but-mismatched
  provenance field always fails; when the model is not loaded
  (`need_model=False` stages `calibrate` / `gate-eval`, via
  `fit_all_gates_zh` → `hybrid_zh`/`cal_single_zh`), provenance is
  mandatory — legacy untagged blobs are rejected instead of trusted.
- Existing delegation fixtures in `test_run_kimi_zh.py` /
  `test_wsb_zh_firered.py` updated to the new key builders + provenance.
- **Deferred (Wave 2)**: re-run `calscore` for wsdL1 with `--no-cache` and
  diff all six gates in `gate_metrics__wsdL1.json` (word/N=0/car gates were
  stale S caches under the old keys).

## F2 — Pretrain VRAM (`experiments/pretrain_encoder.py`) — MAJOR

- `peak_vram_mb()` helper (`torch.cuda.max_memory_allocated()`, peak-stat
  reset before the loop) is written into `history.json` as `peak_vram_mb`
  and logged at end of run. Prior M/L histories have no VRAM field; their
  77.9GB / 67.5GB figures remain live-observed, not artifact-recorded.
- `docs/WSB_SCALING_NOTES.md` §9: L b1024 relabelled
  **"projected (unprobed)"** — linear extrapolation from the single b512
  point, never probed. Probe deferred to Wave 2/3.

## F3 — D1-probe delta (`experiments/wsd_analyze.py`)

- Hard-coded `d1probe_ed2_delta = 0.0023` replaced by `load_d1probe()`:
  scans `diagnose_modeb_wsd*/diagnose_modeb_results.json`, identifies EN
  random-init S/L cells by `meta.checkpoint`, reads
  `D1_encoder_probe.ed2.probe_test_auc_present_vs_nearmiss`. When either
  cell is absent the criterion is emitted as `status: "uncomputed"` with
  `delta: null` (criterion `False`) — never hard-coded. The previously
  cited +0.0023 (0.5467 → 0.5490) is reproduced from artifacts when present.

## F4 — "compute-matched" rename

- `docs/WSB_SCALING_NOTES.md` (§3, §7.3, §9) and
  `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` (5 occurrences): renamed to
  **"param-scaled (compute-proxy)"** with the exposure qualifier
  (M exposure 1/4.61 of S; L 1/27.07; param-count proxy, not measured
  FLOPs). No bare `compute-matched` remains in either file.
- **Flagged for parent (NOT edited — Edith's domain)**:
  `scripts/ws6_build_final_report.py` still contains "compute-matched"
  (H.4b comment ~:2460, telemetry text ~:2485, ~:2610), which propagates
  to `docs/REPORT_V2_FINAL.html`. Rename there on the next report rebuild.
  `experiments/wsd_overnight.sh` header/comment also uses the old term
  (historical run script; left as-is).

## F5/F6/F7 — doc one-liners (`docs/WSB_SCALING_NOTES.md`)

- §3: final-checkpoint-only policy (`steps_to_best_val_auc` diagnostic,
  never used for selection); data-fixed = same items, seed-ordered batches
  (matched-seed exact, cross-seed order differs by construction).
- §6.3c: cross-TTS guard is descriptive, not inferential — report n=3 and
  std alongside every guard claim.

## Tests

- New `tests/unit/test_wsd_wave1_fixes.py` (10 tests): cache keys include
  tag + checkpoint stem; provenance strict/mismatch rejection; pretrain
  VRAM conversion / no-CUDA `None` / `history.json` wiring (code-level,
  no training); `load_d1probe` computes delta from synthetic artifacts and
  reports `uncomputed` when missing.
- Verified with `~/JEPA-Bias/.venv/bin/python` (CPU torch; `.venv-gpu`
  does not exist on this mirror): new file 10 passed; gate-threshold
  delegation tests in `test_run_kimi_zh.py` + `test_wsb_zh_firered.py`
  5 passed.
