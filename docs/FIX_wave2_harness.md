# Wave-2 fix: harness/gate2 re-scoring (2026-12-28/29)

Re-runs of the Wave-1 fixed code (per-item window padding/masking,
tag-keyed caches, VRAM logging). All artifacts under
`outputs/experiments/` (gitignored, server). Pre-fix baselines were
backed up to `logs/fix2_backup_gate2/` and `logs/fix2_backup_harness/`
on the server before any overwrite; pre-fix gate2 summary in
`logs/fix2_pre_gate2.json`, post-fix delta in `logs/fix2_gate2_delta.json`.

## 1. Gate-2 re-score (30 checkpoints, `--skip-train`)

Disc AUC (`present_vs_rest_disc_logit`) moves systematically **down**
for the ZH lineage (mean |Δ| 0.0057 overall; ZH ≈ −0.007, EN ≈ 0):
the pre-fix batch-min truncation was inflating ZH disc scores.
`present_vs_nearmiss_disc_logit` drops ≈ −0.013 (ZH). Verdict criteria
unchanged (disc L−S Δ +0.0008, within 3-seed bands).

| dir | disc_pvr pre → post | Δ | pvn pre → post | auc_s pre → post |
|---|---|---|---|---|
| verifier_p1_improved | 0.744 → 0.7457 | +0.0017 | 0.4967 → 0.5005 | 0.5462 → 0.5357 |
| verifier_zh_p1 | 0.7637 → 0.7556 | −0.0081 | 0.5288 → 0.5135 | 0.5336 → 0.5320 |
| zh s random (x3) | 0.7632–0.7657 → 0.7558–0.7573 | ≈ −0.0075 | ≈ −0.014 | mixed ±0.01 |
| zh m random (x3) | 0.7641–0.7654 → 0.7571–0.7582 | ≈ −0.007 | ≈ −0.013 | mixed |
| zh l random (x3) | 0.7611–0.7665 → 0.7562–0.7586 | ≈ −0.007 | ≈ −0.015 | mixed |
| zh s/m/l pre960h (x9) | ≈ −0.003…−0.010 | | ≈ −0.007…−0.019 | mixed |
| zh_* patch1/b512 (x4) | 0.7615–0.7664 → 0.7550–0.7586 | ≈ −0.007 | ≈ −0.013 | mixed |
| en s/l random (x6) | 0.7393–0.7462 → 0.7382–0.7454 | ≈ −0.001 | ≈ −0.002 | mixed |

Full 30-row table: `logs/fix2_gate2_delta.json` (server).
Note: gate scoring batch raised 16→64 (batch-independence now
guaranteed by the fix; `test_batch_independence.py` passes).

## 2. Harness disc-logit wiring (F-5)

`score_utterance_sliding` now returns `disc_logit_max` alongside the
legacy `disc_max` (prob); `score_words_sliding(disc_space="logit")`
is the zh-harness default (`--disc-space logit`; `--disc-space prob`
kept for comparison). Regression test:
`tests/integration/test_disc_logit_wiring.py`.

Effect on S cell (wsdS1-fix vs wsdS1, same checkpoint
`verifier_scale_s__random__s20261221`): the 1% FPR strict rule is now
**feasible** (threshold 16.97 in logit space, FPR exactly 0.01,
TPR 0.825) instead of rank-fallback with overshoot +0.025 at the
saturated probability ceiling.

## 3. S-cell re-run (wsdS1-fix)

| gate | wsdS1 (prob, pre-fix) | wsdS1-fix (logit) |
|---|---|---|
| jepa_utt_n100 AUC | 0.9709 | **0.9832** |
| jepa_utt_n100 FPR@95TPR | 0.1050 | 0.1175 |
| jepa_utt_n100 ECE iso | 0.0531 | 0.0457 |
| jepa_utt_n0 AUC | 0.9645 | 0.9662 |
| jepa_word AUC | 0.7572 | 0.7144 |
| car_* (all) | unchanged (checkpoint-independent ✓) | |

The word-gate drop is a real effect of the fixed window handling
(21-candidate hybrid re-scored per-item), not a monotone-transform
artifact: logit and prob max-pools are sigmoid-equivalent per
candidate, so the difference comes from the scoring fix.

## 4. wsdL1 six-gate diff (wsdL1-s21, `--no-cache`, logit vs stale wsdL1)

The pre-fix wsdL1 word/n0 gates were numerically identical to wsdS1
and v2zh (stale/shared caches). All six gates move on re-score:

| gate | wsdL1 (stale, prob) | wsdL1-s21 (fix, logit) |
|---|---|---|
| jepa_word AUC / FPR@95 / ECE iso | 0.7572 / 0.5082 / 0.0133 | 0.7342 / 0.4984 / 0.0027 |
| car_word | 0.6622 / 0.7741 / 0.0027 | unchanged ✓ |
| jepa_utt_n0 AUC / FPR@95 / ECE iso | 0.9645 / 0.2375 / 0.0513 | **0.9860 / 0.0975 / 0.0352** |
| car_utt_n0 | 0.6507 / 0.835 / 0.0678 | unchanged ✓ |
| jepa_utt_n100 AUC / FPR@95 / ECE iso | 0.9935 / 0.0350 / 0.0272 | 0.9930 / 0.0300 / 0.0233 |
| car_utt_n100 | 0.5469 / 0.89 / 0.0519 | unchanged ✓ |

## 5. L b1024 pretrain probe — OOM confirmed

`pretrain_encoder.py` L (d_model 768, 12 layers), steps 20,
batch 1024, `--max-chunks 4096`, GPU1:
`torch.OutOfMemoryError: Tried to allocate 1.76 GiB … probe process
had 88.94 GiB in use (87.23 GiB allocated by PyTorch) of 94.97 GiB`
(`logs/fix2_pretrain_l_b1024_probe.log`). The b512 probe remains the
largest feasible L batch (completed 20 steps in the overnight run).
Boundary confirmed with evidence; no b1024 L pretrain attempted.

## 6. L-cell 3-seed replication (wsdL1-s21/s22/s23, logit)

| jepa_utt_n100 | s21 | s22 | s23 | mean ± std (sample) |
|---|---|---|---|---|
| AUC | 0.9930 | 0.9981 | 0.9960 | **0.9957 ± 0.0026** |
| FPR@95TPR | 0.0300 | 0.0025 | 0.0325 | 0.0217 ± 0.0166 |
| ECE iso | 0.0233 | 0.0164 | 0.0271 | 0.0223 ± 0.0054 |
| ECE platt | 0.0374 | 0.0211 | 0.0335 | 0.0307 ± 0.0084 |

All three seeds: strict 1% FPR rule feasible in logit space.
Δ(L 3-seed mean − S-fix) = **+0.0125** (seed-21 only: +0.0098).
The harness OR-branch criterion (≥ +0.005) **HOLDS under
replication** — the single-seed caveat is resolved for the harness
branch. Disc-level gate2 remains flat (Δ +0.0008); the HOLDS verdict
rests on the harness branch only, as pre-registered.

Regenerated `wsd_scaling_curves.{json,md}` with
`--harness-tag-s wsdS1-fix --harness-tag-l wsdL1-s21`:
`verdict_partial.call_partial` = HOLDS via harness.

## 7. Boundaries / anomalies

- Fixed-code sliding-window scoring is much slower than pre-fix
  (batch-max padding vs batch-min truncation): L `score` ≈ 5h and
  `calscore` ≈ 7h per seed at 3-way GPU sharing (GPU1, 100% util,
  350 W, load < 20). Wall-clock for the replication wave ≈ 17 h;
  sequential estimate for the same work was ~13 GPU-hours, so
  concurrency was net-positive only for gate2 (2 workers, CPU-pinned,
  ~5 min for 22 dirs vs ~1 h sequential).
- One Wave-1 device bug found during re-score:
  `span_mask_all` was built on CPU; `.to(target_all.device)` fix in
  `src/jepa_bias/training/train_verifier.py`.
- `verifier_scale_zh_m__random_b1024x31__s20261221` is an empty dir
  (no checkpoint) — excluded from the gate2 re-score; the b1024
  boundary is covered by §5 instead.
