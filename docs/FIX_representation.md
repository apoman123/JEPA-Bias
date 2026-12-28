# FIX Wave 1 — WS-D representation (code + docs)

Date: 2026-12-28. Source: `docs/AUDIT_ws_d_representation.md`. Code + docs
only; the re-runs (final-layer batteries, voice-transfer probes,
seg-grouped splits, joint occlusion, anchor replication) are Wave 2.
No GPU was used. No plan checkboxes changed.

## F1 — Final-layer parameterization
- `experiments/d3_extract.py`: `utt_L{n_layers}` / `ctx_L{n_layers}`
  derived from the checkpoint config (was hardcoded `utt_L4`/`ctx_L4`,
  computed from the final layer regardless of depth). `win_L4` remains
  when `n_layers >= 4` (compat alias; final layer only at S). Added
  per-item `win_len` (the batch-min truncation `VerifierModel.score()`
  applies to every window) and `span_len`; documented that `disc_zw`
  is batch-dependent and != any `win_L*` pool. Helpers
  `final_layer_keys()` / `infer_n_layers()`.
- `experiments/d3_probe_battery.py`: all `win_L4`/`utt_L4`/`ctx_L4`
  probe sites (gate-ED strata, phoneme, bg-word, text_nwords,
  ctx-presence, seg-identity, word identity, speaker/backend/
  noise-floor, headline) now use `final_layer_keys(feats)`, with a
  legacy fallback for old extractions whose `utt_L4`/`ctx_L4` already
  denoted the final layer. Global sets are now all cached `utt_*`/`ctx_*`.

## F3/F4 — Voice transfer + holdout naming
- `probe_transfer()` (fit on one partition only, test on the other):
  `voice_transfer` on the final-layer window pool in both directions
  (~cross_tts -> cross_tts and vice versa), plus
  `leave_one_voice_out_presence` for every voice.
- Slice probes are now labelled `slice_auc_delta_separately_fitted`
  (`voice_gen_delta` kept as a legacy alias); no generalization is
  claimed from separately fitted slices.
- `speaker_holdout_binary` renamed to
  `holdout_voice_label_decodability` (random-split label probe; the
  holdout voice is in the train half) — old key kept as alias.

## F10 — Seg-grouped split sensitivity harness
- `grouped_split_indices()` (group-disjoint, deterministic) and
  `groups=` support in `probe_binary` / `probe_multiclass` /
  `probe_multilabel`. `--grouped` adds a `grouped_sensitivity`
  section (presence, seg identity, bg-word by seg_id). Harness only —
  run in Wave 2.

## F6 — Joint e_h occlusion
- `experiments/d3_attribution.py`: refactored occlusion into
  `occlude_blocks()` / `_occlusion_result()`; added joint occlusion of
  all three e_h blocks (`zeros_joint_eh`, `mean_joint_eh`) alongside
  the unchanged single-block results.

## F7 — Anchor replication harness
- `experiments/d3_anchor_ablation.py`: split into `run_variant()`
  (one variant/seed) + `aggregate_seed_metrics()`; `main()` now loops
  >=3 seeds per variant (default 3, consecutive from `--seed`),
  including same-session k64, writing per-seed
  `d3_anchor_<variant>_s<seed>/` and
  `d3_anchor_<variant>/replication_summary.json`. Script only — run
  in Wave 2.

## F8 — ED-sweep verdict
- `experiments/diagnose_modeb_edsweep.py`: binary H-sim/H-ign verdict
  dropped; reports a descriptive `trend_summary` (res_gap mean/std,
  |s|, pred_sim, ed1->ed5). `load_checkpoint_config()` reads the
  checkpoint's `history.json` (M/L-capable), falling back to
  `EXP_CONFIG` (S only).

## Doc wording — `docs/WSB_REPRESENTATION_NOTES.md`
- SNR -> noise-floor (mel-statistic) proxy decodability throughout
  the headline/tables; §6.2 rewritten accordingly.
- M/L ed-1 framing corrected: below-chance ed-1 also occurs at S
  (s21 0.460), is a win_L4 probe artifact, not ModeB `s`; ED strata
  were swept only on win_L4/utt_L4/ctx_L4, not every layer.
- ZH combined e_h saliency mass corrected to 0.18 (EN 0.12);
  "z_W-only" -> "z_W-necessary; e_h individually inert, joint
  occlusion pending".
- Anchor "±0.001" -> 3-run range 0.744–0.745, single seed, no
  same-session k64 control (replication pending Wave 2).
- `probe_regression` train-half median and seeded torch probe init
  recorded (Wave 1 fixes); §5 table filled with M s21 ed0/ed1 and
  S s21 ed1 values from the audit artifacts.

## Tests
- `tests/unit/test_d3_wave1.py` (10 tests, CPU-only): final-layer keys
  for n_layers=6/12 (+legacy fallback), grouped-split disjointness,
  seeded `probe_binary` determinism, `probe_transfer` train-only fit,
  joint e_h occlusion zeroes exactly the e_h columns, seed-metric
  aggregation, ED-sweep `history.json` config loading. All pass.

## Wave 2 (not done here)
Re-extract (final-layer keys + `win_len`) and re-run batteries at
S/M/L; run voice-transfer + leave-one-voice-out probes; run
`--grouped` sensitivity; run attribution with joint occlusion;
run anchor replication (>=3 seeds x 4 variants incl. k64 control);
re-run ED sweep on M/L checkpoints.
