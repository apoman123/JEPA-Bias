# WS-B/WS-D Scaling Notes — verifier size ladder (S/M/L), init axis, and honest verdict

Status: **IN PROGRESS** (pre-registered 2026-12-28 ~07:25 CST; runs launching).
Owner: WS-D D1+D2 subagent. Plan: `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` §5b.
Server: `apoman@192.168.39.171:~/JEPA-Bias`, GPU1 (RTX PRO 6000, 97.9GB) only; GPU0 foreign serve untouched.
Artifacts: `outputs/experiments/verifier_scale_{s,m,l}__{random,pre960h}__s<seed>/` (gitignored), logs `logs/scale_*.log`.

---

## 1. Design (D1.1) — the ladder

Encoder ladder per plan §5b; predictor **pinned** to the production value
(`pred_n_layers=4`) and the pretrain-only masked predictor pinned to 4
(`mask_pred_n_layers=4`, new backward-compatible knob — `None` = historical
`n_layers` behaviour) so total params stay in the ~50-100M proposal budget:

| level | d_model | n_layers (enc) | n_heads | head_dim | pred_n_layers | mask_pred_n_layers | patch_frames | ffn_mult |
|-------|---------|----------------|---------|----------|---------------|--------------------|--------------|----------|
| S     | 192     | 4              | 6       | 32       | 4             | 4                  | 3            | 2        |
| M     | 384     | 6              | 6       | 64       | 4             | 4                  | 3            | 2        |
| L     | 768     | 12             | 12      | 64       | 4             | 4                  | 3            | 2        |

S = production recipe (verifier_p1_improved / verifier_zh_p1: 192/4/6, ffn2,
disc head, seed 20261221, 4000 steps, batch 8). M/L heads keep head_dim 64.

### Measured parameter table (D1.1 deliverable)

`experiments/wsd_param_table.py` → `outputs/experiments/wsd_param_table.json`
(server, 2026-12-28; production recipe clauses disc_head/lam_disc 1.0/
include_negatives on; vocabs: EN 66 phonemes/27 chars, ZH 692/1942):

| level | lineage | encoder | predictor | masked_pred (unused in verifier training) | tower+head+ced | **total** | **active (total − masked_pred)** |
|-------|---------|---------|-----------|-------------------------------------------|----------------|-----------|----------------------------------|
| S     | EN      | 1.274M  | 1.967M    | 1.918M                                    | 0.07M          | 5.23M     | 3.31M                            |
| S     | ZH      | 1.274M  | 1.967M    | 1.918M                                    | 0.14M          | 5.54M     | 3.62M                            |
| M     | EN      | 7.276M  | 7.547M    | 7.448M                                    | 0.12M          | 22.39M    | 14.94M                           |
| M     | ZH      | 7.276M  | 7.547M    | 7.448M                                    | 0.19M          | 22.75M    | 15.30M                           |
| L     | EN      | 57.069M | 29.545M   | 29.348M                                   | 0.22M          | 116.18M   | 86.83M                           |
| L     | ZH      | 57.069M | 29.545M   | 29.348M                                   | 0.29M          | 116.63M   | 87.29M                           |

Budget check (proposal L416, ~50-100M): **L active = 86.8-87.3M ≤ 100M ✓**.
L *total* (116.2-116.6M) exceeds 100M only because of the
pretrain-only `masked_predictor` (29.3M) that VerifierModel always builds for
checkpoint compatibility but that receives no gradient during verifier
training. Without pinning `mask_pred_n_layers=4`, L total would be ~146M
(pred+mask both at 12 layers) — the pin is what keeps the budget.
ZH S total 5.54M matches the production verifier_zh_p1 measured 5,536,097
within vocab drift (current vocab_zh_nm.json vs the one at p1 training time).

Secondary axes (noted, not in the primary grid): `patch_frames` 3→1 (RC1
resolution — 3× tokens, ~3× compute), predictor depth (A16 `pred_n_layers`
2/12). Both wired via the same flags.

## 2. Wiring (D1.2)

- `src/jepa_bias/training/train_verifier.py`: `VerifierConfig` gains
  `mask_pred_n_layers` (default `None` = `n_layers`, backward compatible);
  `from_dict` accepts an A16-style flat `model` section
  (`d_model/n_layers/n_heads/ffn_mult/patch_frames/pred_n_layers/
  mask_pred_n_layers/disc_hidden`) that wins over encoder/predictor/text_tower
  sections; `training` still wins last.
- `experiments/common.py`: `add_size_args()` / `apply_size_args()` — shared
  CLI wiring: `--d-model --n-layers --n-heads --pred-n-layers
  --mask-pred-n-layers --patch-frames --ffn-mult --config-override <json>`;
  flags + JSON deep-merge into `cfg["model"]` (any other JSON sections merge
  directly).
- `experiments/train_verifier_exp.py` + `train_verifier_zh.py`: size flags
  wired; ZH gains `--pretrained-encoder` (EN mirror) for the init axis; both
  `eval_fn`s gain `val_fpr_at_95tpr` (D1.3 early-stop/convergence monitor);
  `history.json` gains `peak_vram_mb` + `steps_to_best_val_auc`;
  `gate2_results.json` meta gains `size` + `peak_vram_mb`.
- `experiments/diagnose_modeb.py`: rebuilds the model from the checkpoint's
  sibling `history.json` config when present (M/L-size probes); falls back to
  S-sized `EXP_CONFIG`.
- Tests: `tests/unit/test_verifier_scale_wiring.py` — from_dict mapping +
  precedence, flag/JSON flow, exact param counts at S/M/L (hard-coded measured
  integers), budget guard (L active ≤ 100M), backward-compat default.
  Server suite green for touched files (20 passed, 2026-12-28).

## 3. Pre-registered protocol (D1.3) — registered BEFORE any ladder run

**Data-fixed**: ZH lineage `experiments/data/inserted_zh/{train,gate}`
(3000 train / 1800 gate items — verified identical across levels in every run
log); EN lineage `inserted/{train,gate}` (3000/1800). Identical items,
identical `build_training_batches` semantics (seed-dependent sampling uses the
run seed, same at every level).

**Seeds**: 20261221, 20261222, 20261223 (≥3, Gate 4/A18). Mean±std reported.

**Steps/batch/exposure — the VRAM-vs-comparability tension (deviation, reasoned)**:
User directives: (a) D1.3 original — steps fixed 4000 (production value);
(b) standing VRAM directive — "把 vram 用滿才有最好的效率", batch tuned to
saturate ~85-95GB per level; (c) suggested fairness design — fix total sample
budget (production S = 4000×8 = 32k), batch = VRAM-optimal, steps = budget/batch.

Measured facts that force a decision: M probe (batch 8) peaks at **772MB**
VRAM and 0.039 s/step; a VRAM-saturating batch at M would be ~1500-2000, at L
proportionally more — under design (c) that leaves **~16-21 gradient steps**
per run (32k/1536), i.e. severely under-optimized models whose "size effect"
would be dominated by the optimization-budget effect. The two directives are
mutually exclusive at this parameter scale (5-117M params on a 96GB GPU).

**Pre-registered choice — two tracks**:
- **Track A (primary, verdict track)**: batch 8 × 4000 steps at EVERY level
  (= production protocol exactly). Data, exposure (32k items), update count,
  schedule shape, and lr are identical across S/M/L; **only model size
  varies**. Wall-time/VRAM per level become the dependent compute axis (which
  is exactly what D2.6's compute-performance tradeoff asks for). VRAM stays
  modest (M: 0.8GB measured; L: see results) — documented as the physical
  consequence of the scale range, not an oversight; saturation would require
  destroying update-count comparability.
- **Track B (VRAM-efficiency regime, at L only)**: batch sized toward VRAM
  saturation under the 32k sample budget (probe-derived; see §6), steps =
  32k/batch, 1-2 seeds. Purpose: (i) honour the VRAM directive in a
  non-conflicting regime, (ii) test verdict robustness to the batch/steps
  regime. If Track-B L ≈ Track-A L within 3-seed CI, the regime choice is
  immaterial to the verdict and the saturating config becomes the efficiency
  recommendation.
- lr schedule: unchanged (warmup_frac 0.05 + cosine over `steps`, peak lrs as
  production). No lr-batch coupling — larger-batch Track B runs keep
  production peak lr; **documented deviation** (linear-scaling rule not
  applied; conservative for large batch).

**Init axis (user directive 2026-12-28: 960h, not 116h)**:
- Primary comparison = random-init at all levels (the 116h/960h pretrain
  encoders are S-size only — shapes do not load into M/L encoders).
- **S-size init axis**: random vs 960h pretrain.
  - EN lineage: `ws4_gate_960h_s20261221-22-23` are **ready-made** 3-seed
    EN S runs with 960h init (inventory §4: config matches protocol — S
    192/4, 4000 steps, disc head, seeds 21/22/23, EN inserted 3000/1800).
    REUSED, not re-run.
  - ZH lineage: 3 new runs `verifier_scale_s__pre960h__s<seed>` (cross-lingual
    init: EN-data-pretrained encoder into ZH verifier training — the only
    pretrain asset that exists; noted as a limitation).
- **M/L size-matched 960h pretrain (D1.7): OUT OF SCOPE this session** —
  pre-registered boundary with measured-basis estimate: S pretrain = 28k steps
  × batch 1024 in 15,499s (0.553 s/step, 3.19M encoder). Compute-matched
  budget for M (encoder 7.28M, ~5-6× per-step FLOPs at batch 1024) ≈ 5k steps
  ≈ **~4h**; for L (45× params) ≈ 600-700 steps ≈ **~4h+**. Both exceed the
  session budget that the primary ladder (≈2h) plus evaluation needs. The plan
  itself provides the escape clause ("若 L 造價過高→文件化 boundary＋init 軸
  scope 到 S"). If a future session runs size-matched pretrains, use
  `experiments/pretrain_encoder.py` with `--d-model/--n-layers` (wired the
  same way) + VRAM-saturating batch, segments_960h (located: §4).

**Early stop**: `val_fpr_at_95tpr` logged every 500 steps in `val_history`
(new); no automatic early stopping (production runs to 4000); `steps_to_best_val_auc`
recorded per run. If a run's val curve shows clear degradation, it is reported
as-is (honest scope), not truncated.

**Grid (cost-first, pre-registered)**:
- Phase 1 (ZH primary): S×3 + M×3 + L×3 random (Track A) + S×3 pre960h = 12 runs.
  Cost basis (measured): S ≈ 7 min/run, M ≈ 4 min/run (probe: 400 steps =
  15.6s), L ≈ probe-extrapolated (§6). Phase-1 estimate ≈ 1.5-2h.
- Phase 2 (conditional, decided after L timing): EN replication S×3 + L×3
  random; Track B L ×1-2; D2.5 resolution axis (patch_frames=1) at S ×1 seed.
- **No grid reduction needed for phase 1** if L ≤ 45 min/run (measured below);
  reduction rule pre-registered: if L Track-A extrapolation > 90 min/run, drop
  EN-L replication and Track-B second seed, keep L×3 (verdict-critical).

## 4. D1.6 inventory — 960h assets (completed 2026-12-28)

- **`outputs/experiments/encoder_pretrain_960h/`**: COMPLETE and healthy.
  `encoder_pretrain.pt` (step 27999; keys encoder/masked_predictor/
  target_encoder/optimizer/config/history; 52 encoder tensors; S-size shapes
  patch.weight [192,128,3], anchor_head.bias [64]; n_params 3,192,256).
  `history.json`: config steps 28000 / batch 1024 / win_len 32 / lr 3e-4 /
  seed 20261221 / splits train,dev / segments_dir segments_960h; total_seconds
  15,499 (258.3 min); convergence healthy: l_pred 46.3 (step 0) → 3.47 (final),
  anchor_entropy 4.062 @ 97.7% (log `logs/pretrain_960h_v2.log` ends
  "pretraining done in 258.3 min").
- **`encoder_pretrain_960h_crashed_step499/`**: old failed attempt (v1 log
  `logs/pretrain_960h.log` ends silently at step 599, no traceback — external
  kill; superseded by v2). Per user directive: NO crash diagnosis needed.
- **`ws4_gate_960h_s20261221-22-23/`**: 3 existing EN verifier runs WITH
  960h-pretrained encoder init. Meta verified: encoder 192/4 (S), 4000 steps,
  disc head on, seeds 20261221-22-23, EN inserted 3000/1800, train_seconds
  413/546/456, gate2_results.json + scores.npz present. **Protocol-compatible
  → reused as the EN S init-axis data points** (gate2: disc p-vs-rest
  0.7491/0.7455/0.7475; residual s AUC 0.5092/0.5301/0.4933; ECE iso
  0.0311/0.0303/0.0283).
- **segments_960h**: located at `~/JEPA-Bias/experiments/data/segments_960h/`
  (train/dev/test .npz+.json; LibriSpeech rare5k clean segments per
  `pretrain_encoder.py` docstring). The v2 pretrain executed from the old repo
  path `/home/apoman/PreVer-Bias` (log timestamps) but the assets live in the
  current repo's `experiments/data/`.

## 5. Pre-registered criteria (D1.5, from plan — verbatim scope)

Scaling **HOLDS** = L vs S: disc p-vs-rest AUC ≥ +0.01 OR harness AUC
≥ +0.005 OR D1 probe ed-2 AUC ≥ +0.03, AND ECE iso < 0.05, AND no ModeA
regression. **PLATEAU** = all deltas within 3-seed CI. **NEGATIVE** =
degradation. Honest scope: ModeB ed-1 acoustic-identity = information-
theoretic boundary (scaling cannot fix it); ceiling effect (harness 0.9749
already high) — report as-is.

Known baselines for reference: EN diagnostic gate2 disc p-vs-rest 0.744
[0.722,0.766] (p1_improved, single seed); residual s 0.5462; CAR 0.5994.
ZH p1: disc pvr 0.7637, residual s 0.5336; harness gate jepa_utt_n100 AUC
0.9749 / FPR@95T 0.1125 / ECE iso 0.0466. D1 probe (EN, S, random): ed-1
0.5389 / ed-2 0.5775 test AUC (train 0.93-1.0 overfit).

## 6. Results

### 6.1 Timing/VRAM probes (measured 2026-12-28, ZH data, GPU1)

| probe | size | batch | steps | train_seconds | s/step | peak VRAM | 4000-step extrapolation |
|-------|------|-------|-------|---------------|--------|-----------|-------------------------|
| M     | 384/6 pin4 | 8 | 400 | 15.6 | 0.039 | 772MB | ~2.6 min train (+~2 min prep) |
| L b8  | 768/12 pin4 | 8 | 100 | TBD | TBD | TBD | TBD |
| L b64 | 768/12 pin4 | 64 | 60 | TBD | TBD | TBD | Track-B candidate |
| L b256| 768/12 pin4 | 256 | 30 | TBD | TBD | TBD | VRAM headroom |

### 6.2 Per-run cost table (Track A)

TBD — filled from `history.json` (train_seconds, peak_vram_mb,
steps_to_best_val_auc) of every `verifier_scale_*` run.

### 6.3 Scaling table (size × metrics × seeds, mean±std)

TBD — from `gate2_results.json` (modeb disc/s/contrast AUCs, ECE, sep,
fpr@95tpr, cross-TTS) + D1 probe + harness re-score.

### 6.4 Scaling curves

TBD — `outputs/experiments/wsd_scaling_curves.json` + `.md`.

### 6.5 Verdict vs D1.5

TBD — honest holds/plateau/negative.

## 7. Deviations & honest boundaries (running list)

1. **Track-A batch/steps vs VRAM directive** (§3): primary ladder keeps
   production batch 8 × 4000 steps at all levels for update-count comparability;
   VRAM saturation is physically incompatible with the 32k sample budget at
   this scale. Track B quantifies the saturating regime at L. Deviation from
   the literal "batch tuned to saturate VRAM" clause, reasoned + pre-registered.
2. **mask_pred_n_layers pin** (D1.1): new config knob; without it L total is
   ~146M (over budget). Active params (the trainable-in-verifier-training set)
   are the budget-relevant quantity: L = 87.3M ≤ 100M.
3. **Init axis scoped to S** (D1.7): M/L size-matched 960h pretrain estimated
   ~4h each compute-matched — out of session budget; boundary documented with
   the estimate basis (§3). ZH init axis uses the EN-data 960h encoder
   (cross-lingual; only asset that exists).
4. **D1 probe lineage**: `diagnose_modeb.py` is EN-only (EN g2p/vocab); the
   ZH ladder's near-miss separability is reported via gate2
   present-vs-nearmiss AUCs (score-level analogue). D1-probe criterion applied
   to the EN replication lineage.
5. **Harness re-score scope**: the 0.9749-family gate metrics come from the
   full `run_v2_zh.py` chain whose caches are tag-keyed (not checkpoint-keyed);
   a faithful re-score needs a fresh-tag chain re-run (cost assessed in §6.2
   addendum). Pre-registered reduction: re-score S vs L at 1 seed each via the
   score→gate-eval path if ≤ 45 min/ckpt; otherwise report gate2 disc AUC as
   the primary scaling metric and document the boundary.

## 8. Runbook

```bash
# server, GPU1 only. Python = ~/JEPA-Bias/.venv-gpu/bin/python (absolute paths).
cd ~/JEPA-Bias

# param table (D1.1)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/wsd_param_table.py

# unit tests (D1.2)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python -m pytest tests/unit/test_verifier_scale_wiring.py -q

# single run template (Track A)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/train_verifier_zh.py \
  --seed 20261221 --d-model 384 --n-layers 6 --n-heads 6 \
  --pred-n-layers 4 --mask-pred-n-layers 4 \
  --output-dir outputs/experiments/verifier_scale_m__random__s20261221

# full phase-1 grid (sequential, logs/scale_*.log)
nohup bash experiments/wsd_ladder_grid.sh > logs/scale_grid_phase1.log 2>&1 &

# D1 probe (EN lineage, any size — config auto-read from history.json)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/diagnose_modeb.py \
  --checkpoint outputs/experiments/verifier_scale_l__random__s20261221/checkpoint.pt \
  --output-dir outputs/experiments/diagnose_modeb_wsd_l_s20261221
```