# FIX — WS-D follow-ups Wave 1 (code + docs only)

Source: `docs/AUDIT_ws_d_followups.md` (read-only audit, no BLOCKER/MAJOR).
Scope: Wave 1 = code + doc fixes. Re-runs (projection head-arm refit,
voicecal E1 train-fit) are **Wave 2** and were NOT run here. GPU-free
smoke tests only; local commit only, no push.

## Changes

| Audit ref | File | Fix |
|---|---|---|
| F4 | `experiments/wsb_followup_voicecal.py` | V-TRANS docstring "median" → "mean" (code already used `np.mean`); also V-STRICT centering wording and `median_v(off)` → `mean_v(off)` in the docstring. |
| F3 | `experiments/wsb_followup_voicecal.py` | E1 now fits offsets on inserted TRAIN items only (E3-style, label-free, no gate data in fit) and is evaluated on gate. E3 kept as a legacy alias with the identical formula. `apply_and_eval` skips E1 when the train extraction is missing (as it did for E3). |
| F1 | `experiments/wsb_followup_projection.py` | Head-arm nuisance directions fit on the wsb TRAIN extraction (`tr_*` final-layer pools), not on gate `disc_zw`. `fit_directions(..., fit_cross=False)` skips the cross-TTS probe (train set has no holdout voices); the train extraction has no SNR proxy, so head-arm Q = speaker (+ backend, ZH) only — documented in code and in the head-retrain `note`. New `_load_train_meta` helper. |
| F6 | `experiments/wsb_followup_hardnm.py` | New `repair_degenerate_batch`: trims redundant control spans of the offending item (last-first, then shortens a single remaining control) until one frame stays unmasked — the batch of 8 and the item itself are retained. Whole-batch skip remains only as a last resort for unrepairable batches. `degenerate_items_repaired` + `degenerate_batches_skipped` are emitted unconditionally (including 0) in both `history.json` and the gate2 meta. Input batch is not mutated. |
| — | `tests/unit/test_ws_d_followups_wave1.py` | 8 CPU tests: F4 docstring/code mean consistency; F3 E1 train-only fit (gate means must not leak), E1-requires-train, E1==E3 alias; F6 repair trims only the offending item, clean-batch no-op, unrepairable candidate-alone returns original; F1 train-fit `fit_cross=False` path + orthonormal Q. |
| — | `docs/WSB_FOLLOWUP_NOTES.md` | New §10: Wave-1 fixes + Wave-2 re-run plan. No plan checkbox changes. |

## Incidental fix (discovered while smoke-testing)

- `experiments/d3_probe_battery.py`: `SEED`, `N_PERM`, `N_BOOT` were used
  in function default arguments before being defined, making the module
  unimportable (which blocked importing `wsb_followup_voicecal.py` and
  `wsb_followup_projection.py`). Constants moved above the first use;
  values unchanged.

## Verification

- `pytest tests/unit/test_ws_d_followups_wave1.py -q` → **8 passed**
  (local `.venv`, CPU; the task-named `.venv-gpu` exists only on the
  server — not pip-modified anywhere).
- All three edited experiment modules import cleanly after the
  `d3_probe_battery` fix.

## Wave-2 re-run plan (not run in Wave 1)

1. Projection head-arm refit (train-fit directions) for en_p1 / zh_p1 /
   scale_m21 / scale_l21; compare head-arm AUCs vs pre-fix gate-fit §4
   values.
2. Voicecal `--mode apply` for en_p1 / zh_p1 with train-fit E1; expect
   E1 ≈ former E3_V-STRICT, not the former in-sample E1.
3. Hard-nm full retrain: optional only (repair affects ≤6 previously
   skipped ZH cycles); same GPU-gated recipe if wanted.
