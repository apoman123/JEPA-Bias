# FIX — Wave 1 core gate (from `docs/AUDIT_core_gate.md`)

Date: 2026-12-28. Scope: F-1 (window truncation), F-2 (silent infeasible
gate threshold + EN rank fallback), F-3 (stale Gate-2 calibration block),
F-7 / 1b / 3a / 3b (doc wording). Implementation only — no gate sets were
re-scored (Wave 2 re-scores with the fixed scoring), no plan checkboxes
were changed, no push.

## F-2 — `CalibratedGate.fit` infeasibility signaling

`src/jepa_bias/models/calibrator.py`: `fit()` now sets `self.infeasible`
(False when a unique-probability threshold meets `target_fpr`), plus
`self.achieved_fpr` / `self.achieved_tpr` (calibration-split rates at the
chosen threshold), and emits a `UserWarning` when infeasible. Backward
compatible: still returns `self`; the threshold is still the historical
max-probability fallback when infeasible — callers must now check the
flag instead of quoting the target as achieved.

Consumers updated to report achieved FPR next to the target:

- `experiments/train_verifier_exp.py::calibrate_and_report` — each
  per-alpha block now carries `target_fpr`, `calib_achieved_fpr`,
  `calib_achieved_tpr`, and `infeasible` alongside the eval-half
  `achieved_fpr`/`tpr`.
- `experiments/run_v2_core.py` and `experiments/run_v2_zh.py` gate-eval —
  every utt gate summary now records `deploy_threshold` (rule, threshold,
  achieved `fpr`/`tpr`, `target_fpr`, and for the rank fallback `k`,
  `tie_mass_frac`, `overshoot`). `_gate_summary` operating points already
  carried achieved `fpr` per target.

## F-2 — EN rank fallback (port of ZH `run_v2_zh.py` pattern)

`experiments/run_v2_core.py` gains `_utt_deploy_threshold(stat, labels,
deploy_fpr)`: strict `threshold_at_fpr` when `strict_feasibility` passes,
else the ceiling-aware rank rule (`jepa_bias.eval.recalibration.rank_threshold`)
with honest overshoot recording. `compute_gate_thresholds` uses it for all
utt gates (previously the inert `max+1` sentinel silently collapsed
large-N EN utt arms onto `no_gate`) and stores per-(gate, N) metadata in
`thr["utt_meta"]`. `run_v2_zh.py` now imports the shared implementation
from `run_v2_core` instead of carrying a zh-local copy (parity test:
identical threshold + meta on saturated and strict splits).

## F-1 — Window truncation replaced by per-item pad/mask

`src/jepa_bias/training/train_verifier.py::score`: windows are padded
(zero) to the batch **maximum** length instead of truncated to the batch
minimum. All pooling is masked: mean residual over valid frames only;
`phoneme_max` slices each item to its valid length before segmenting;
`ced_anchor` and the disc-head `z_W` pool are masked means. Padded query
positions are masked out of decoder self-attention
(`ConditionalPredictor` gained an optional `tgt_key_padding_mask`), so
pad count cannot leak into real-position predictions. `score()` returns a
`window_mask` (B, W); `prediction_loss`/`verifier_loss` accept it and
exclude padded positions from L_pred (maskless callers unchanged).

Regression test: `tests/integration/test_batch_independence.py` — an item
(window 20 or 45) scored alone vs in a mixed batch gives identical `s`,
residuals, and disc-head outputs (tolerances ~1e-6; `s` 5e-5 because
z-normalization amplifies ~1e-7 residual float noise — the old truncation
shifted scores by O(0.1)).

## F-3 — Gate-2 calibration regenerated from stored npz

`scripts/regen_gate2_calibration.py` recomputes the `calibration` block
CPU-only from `gate2_scores.npz` with current code (npz + JSON pulled
from the server, regenerated locally, written back to the server
`outputs/` and force-added locally — `outputs/` is gitignored). Diff vs
stored:

| field | stored | regenerated |
|---|---|---|
| `ece_isotonic` | 0.0974 | **0.0485** |
| `gate_isotonic[*]` threshold | 0.415584 | 0.415584 (unchanged) |
| `gate_isotonic[*]` achieved_fpr / tpr (eval half) | 0.987 / 0.9965 | **0.0764 / 0.0912** |
| `gate_isotonic[*]` calib achieved_fpr / tpr | (not recorded) | 0.0769 / 0.1016, `infeasible: true` |
| `ece_platt` | 0.0355 | 0.0355 (exact) |
| `gate_platt[*]` thresholds / achieved | — | exact (only new `target_fpr`/`calib_*`/`infeasible` fields added) |
| separations | — | unchanged |

All other sections of `gate2_results.json` are preserved. Regeneration
check: rerun the script with `--check-only` against the stored npz; it
must print no diffs for `ece_*`/thresholds/achieved values.

## Docs wording (F-7, 1b, 3a, 3b)

- "precision 0.981–0.992" → **AUC 0.981–0.992** everywhere it named the
  P4.2 disc-head figure (`docs/proposal.md`, `docs/V2_PRECISION_PLAN.md`,
  `docs/PROGRESS_REPORT.md`, `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md`); the
  surrounding "carrying precision" phrasing was corrected to
  "carrying discrimination (AUC)". The residual 0.24–0.32 range was
  already AUC.
- ZH disc AUC is labelled by source where quoted: **0.7637** =
  harness-default checkpoint `verifier_zh_p1`; **0.7615** = ladder
  patch1 run.
- Random-init scope: p1 runs only. `pre960h` arms load a pretrained
  (960h) encoder — noted in `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` and
  `docs/PROGRESS_REPORT.md` scaling tables.
- Early-stop / val≠test / checkpoint-selection claims withdrawn in
  wording: `val_fpr_at_95tpr` is **monitor-only**, the **final
  checkpoint** is used unconditionally, and the monitor evaluates on a
  gate-set subset (`docs/proposal.md`, `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md`).
  No checkbox states were changed.

## Tests

- `tests/unit/test_core_gate_wave1.py` — CalibratedGate infeasibility
  flag + warning + achieved rates (feasible and infeasible cases),
  backward-compatible `fit`, EN/ZH `_utt_deploy_threshold` parity
  (rank fallback + strict), zh re-export identity,
  `calibrate_and_report` schema.
- `tests/integration/test_batch_independence.py` — F-1 batch-composition
  independence (above).
- Fixture fix: `tests/integration/test_modeb_improvements.py`
  `_tiny_config` `max_win` 128 → 256 (its spans are 143 frames; the old
  batch-min truncation hid that they exceeded `max_win`).

Verified: 95 tests pass across the touched areas (calibrator, losses,
mode-B, v2 core, recalibration, zh utt gate, score internals, batch
independence). Local runs used the mirror's `.venv/bin/python`
(CPU torch); the server `.venv-gpu` was only used to fetch the npz/JSON
and write back the regenerated artifact.
