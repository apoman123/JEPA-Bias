# FIX — WS-C + B1.2 Wave 1 (code + docs only)

Date: 2026-12-28 · Source audit: `docs/AUDIT_ws_c_b12.md` (Agent D).
Wave 2 (GPU, >=2-seed beta replication) is intentionally NOT run here;
only the harness is built.

## F1 — CRC semantics (`src/jepa_bias/eval/conformal_threshold.py`)
- `crc_monotone_select` now implements the CRC offset of Angelopoulos et
  al. 2208.02814: `lambda_hat = min{j : R_hat(j) <= alpha - 1/(n+1)}`
  (previously the plain empirical `R_hat <= alpha` rule, which carries
  no expected-risk guarantee). Returns `crc_threshold`; abstains when
  `alpha - 1/(n+1) < 0`.
- Tests pin the semantics: a candidate with risk in
  `(alpha - 1/(n+1), alpha]` is empirically feasible but must not be
  selected; granularity-floor abstention. The function was unused by
  the runner, so no headline number changes.

## F3 / F9a — LTT ordering + conformal wording
- LTT docs corrected: the selected upper set `{t : p(t) <= delta}`
  equals the fixed-sequence procedure when hypotheses are tested in
  **descending** t (easiest first, stop at first failure). The
  ascending scan picks the same smallest feasible t, but that is not
  the justification. New test verifies descending/ascending equivalence.
- Conformal docs corrected: threshold is the **smallest feasible**
  candidate (max-TPR), not "largest".

## F6 — `mc_conformal_coverage`
- Dropped misleading `within_bound_frac` (fraction of replicates with
  observed rate <= bound; ~0.66 at m_cal=400 despite correct mean).
  Replaced by `within_sampling_error_frac`: fraction within 2 binomial
  SEs of the tie-aware bound -- a sampling-noise diagnostic, not a
  validity measure. Guarantee is on E[FA].

## F4 — Magnitude-match wording (`experiments/run_ws2_lm_beta.py`)
- Rephrased everywhere as **maximum-magnitude-matched (beta_max =
  alpha)**: LM arms inject `beta * w`, `w in [0.05, 1]`, so only the
  maximum matches uniform alpha=4; N=0 equality is forced (w=1).
- `stage_full` now records `mean_effective_magnitude` (mean of `beta*w`
  over all pos+anti bias-list words) per N/beta in `full.json` and the
  summary table.

## F2 — zh CTC blank identity (`experiments/run_ws2_zh_ctc.py` + regen)
- Blank-scan CER is **unidentifiable** (candidates collapse
  identically); blank_id is the `resolve_blank_id` `<pad>` convention,
  validated only via AUC/e2e. The scan no longer overrides the
  convention on ties (only a uniquely, strictly best CER can).
  `_render_summary` wording downgraded accordingly.
- No local `cal.json`/`e2e.json` exists (server artifacts, gitignored),
  so instead of a fabricated committed summary: added
  `experiments/regen_zh_ctc_summary.py` which regenerates
  `ws2/zh_ctc/summary.md` from the current server `cal.json` (+
  `e2e.json` when present) with the unidentifiable wording. Run it on
  the server and commit the regenerated doc (or keep this script as
  the source of truth).

## F5 — C2.3 sweep in-sample (`experiments/run_ctc_firstpass.py`)
- Sweep header, `results.json` meta (`sweep_note`), and summary heading
  now label the threshold sweep **in-sample**: thresholds are quantiles
  of the eval anti pool and FA is reported on the same pool. Headline
  rests on the deploy-threshold table (from `ctc_hybrid.json`).

## F7 — Beta-selection replication harness (`run_ws2_lm_beta.py`)
- `stage_select` refactored to `_select_one_seed` + multi-seed driver.
  `--select-seeds 31,32,33` (>=2) writes `select_replication.json`
  (per-seed detail) and an aggregate `select.json` (mean curve +
  modal consensus `selected_beta`, vote ties broken by mean criterion).
  Single-seed behaviour unchanged. Harness only -- not run here.

## F9b/c — Registry cosmetics (`src/jepa_bias/benchmarks/registry.py`)
- Tier-1 section header now notes X-LANCE is demoted to `tier=3`
  (listed only for historical ordering).
- DVPA note aligned with `dyn_vocab.py`: deviations are **D1-D3 plus
  the unnumbered actuation deviation** (previously claimed D1-D4 /
  actuation = D4). Same correction applied to `run_ws2_zh_ctc.py`.
- No phantom files created: `experiments/build_warmup_registry.py` /
  `configs/warmup_registry.yaml` do not exist; `registry.py` is the
  only registry.

## Verification
- `.venv/bin/python -m pytest tests/unit/test_conformal_threshold.py`
  (local `.venv-gpu` is server-only and absent here): **21 passed**.
- `py_compile` clean on all touched files; registry import confirms
  X-LANCE tier=3; regen script smoke-tested on a synthetic `cal.json`.
- No GPU used; no plan checkbox changes; local commit only, no push.
