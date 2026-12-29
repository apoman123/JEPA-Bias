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

**Data-fixed, precisely**: same item set at every level; batch *order* is
seed-dependent (`build_training_batches(..., seed=int(cfg["seed"]))`) —
matched-seed comparisons across levels are exact, cross-seed order differs
by construction. **Checkpoint selection: final checkpoint only**;
`steps_to_best_val_auc` is diagnostic and is never used for selection.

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
  × batch 1024 in 15,499s (0.553 s/step, 3.19M encoder). Param-scaled (compute-proxy)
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

### 6.1 Timing/VRAM probes (measured 2026-12-28, ZH data, GPU1; probes deleted after use)

| probe | size | batch | steps | train_seconds | s/step | samples/s | peak VRAM | note |
|-------|------|-------|-------|---------------|--------|-----------|-----------|------|
| M     | 384/6 pin4 | 8   | 400 | 15.6 | 0.039 | 205 | 772MB | 4000-step extrapolation ≈ 2.6 min train |
| L     | 768/12 pin4 | 8  | 100 | 6.4  | 0.064 | 125 | 2,984MB | 4000-step extrapolation ≈ 4.3 min train |
| L     | 768/12 pin4 | 64 | 60  | 13.6 | 0.227 | 281 | 11,308MB | batch throughput wins |
| L     | 768/12 pin4 | 256 | 30 | 26.5 | 0.883 | 290 | 39,663MB | throughput ceiling ~290 samples/s; VRAM ≈ 1.9GB + 0.147GB/item → saturating batch ≈ 512-560 |

### 6.2 Per-run cost table (Track A, batch 8 × 4000 steps, ZH, 3 seeds)

| group | train_seconds mean±std | peak VRAM | steps_to_best_val_auc |
|-------|------------------------|-----------|------------------------|
| zh S random   | 186.6 ± 13.3 | 280MB | 499 / 1499 / 1999 |
| zh M random   | 199.8 ± 17.4 | 775MB | (see history.json) |
| zh L random   | 260.2 ± 54.0 | 2,992MB | (see history.json) |
| zh S pre960h  | 168.7 ± 3.1  | 280MB | (see history.json) |

Compute-performance tradeoff read: S→M wall time is flat (GPU under-saturated
at both sizes — per-step overhead dominates); S→L is +39% wall time for
21× active params. At batch 8 NONE of the levels saturates VRAM (max 3GB of
98GB) — the physical consequence of the 5.5→117M scale range on a 96GB GPU
(§3/§7.1); Track B quantifies the saturating regime.

### 6.3 Scaling table (gate2 family, 3-seed mean±std unless noted)

| group | disc p-vs-rest | disc p-vs-nearmiss | s p-vs-rest | s p-vs-nearmiss | ModeA r_a | ECE iso | fpr@95T | train_s | VRAM |
|-------|----------------|--------------------|-------------|-----------------|-----------|---------|---------|---------|------|
| zh S random (n=3)  | 0.7644±0.0013 | 0.5298±0.0020 | 0.5352±0.0127 | 0.5039±0.0031 | 0.5445±0.0220 | 0.0451±0.0160 | 0.8872±0.0128 | 186.6±13.3 | 280MB |
| zh M random (n=3)  | 0.7646±0.0007 | 0.5295±0.0013 | 0.5383±0.0154 | 0.5148±0.0123 | 0.5245±0.0367 | 0.0398±0.0054 | 0.8939±0.0205 | 199.8±17.4 | 775MB |
| zh L random (n=3)  | 0.7645±0.0030 | 0.5290±0.0059 | 0.5236±0.0026 | 0.4950±0.0124 | 0.5377±0.0592 | 0.0422±0.0066 | 0.8639±0.0059 | 260.2±54.0 | 2,992MB |
| zh S pre960h (n=3) | 0.7678±0.0035 | 0.5357±0.0070 | 0.5186±0.0221 | 0.5016±0.0130 | 0.4506±0.0177 | 0.0460±0.0071 | 0.8542±0.0319 | 168.7±3.1 | 280MB |
| zh M pre960h (n=3, overnight) | 0.7661±0.0027 | 0.5322±0.0055 | 0.5264±0.0123 | — | — | 0.0345±0.0076 | — | 308.4±1.1 | 775MB |
| zh L pre960h (n=3, overnight) | 0.7608±0.0037 | 0.5217±0.0073 | 0.5234±0.0062 | — | — | 0.0292±0.0022 | — | 381.1±2.0 | 2,992MB |
| en S random (n=3)  | 0.7425±0.0029 | 0.4944±0.0036 | 0.5273±0.0278 | 0.5254±0.0146 | 0.4930±0.0130 | 0.0365±0.0064 | 0.9131±0.0399 | 148.7±11.7 | 258MB |
| en L random (n=3)  | 0.7430±0.0035 | 0.4937±0.0073 | 0.5342±0.0142 | 0.5183±0.0128 | 0.5422±0.0313 | 0.0368±0.0010 | 0.8689±0.0149 | 216.3±8.4 | 2,931MB |
| en S pre960h ws4-reuse (n=3) | 0.7474±0.0018 | 0.4986±0.0035 | 0.5109±0.0185 | 0.5156±0.0141 | 0.3969±0.0188 | 0.0299±0.0014 | 0.8806±0.0093 | 472.0±67.9 | — |
| zh S patch1 (n=1, D2.5) | 0.7660 | 0.5333 | 0.5532 | 0.5043 | 0.5512 | 0.0337 | 0.8500 | 170.8 | 279MB |
| zh L patch1 (n=1, D2.5) | 0.7615 | 0.5230 | 0.5094 | 0.4906 | 0.5352 | 0.0380 | 0.8600 | 195.4 | 2,990MB |
| zh L TrackB b512×62 (n=1) | 0.7663 | — | 0.5199 | — | — | 0.0407 | — | 104.9 | **77,376MB (79%)** |
| zh M TrackB b1024×31 (n=1) | FAILED — masking guard ("masked spans cover the entire utterance") at batch 1024 | | | | | | | | |
| zh M TrackB b512×62 retry (n=1) | 0.7664 | — | 0.5159 | — | — | — | — | 28.9 | 25,691MB (26%) |

### 6.3b D1 probe (diagnose_modeb, EN lineage, 1 seed each; linear probe on pooled z_W, present-vs-nearmiss test AUC)

| checkpoint | ed-1 | ed-2 | note |
|------------|------|------|------|
| en S random (verifier_scale_en_s__random__s20261221) | 0.5223 | 0.5467 | train 0.92-1.00 (overfit pattern unchanged) |
| en L random (verifier_scale_en_l__random__s20261221) | 0.5546 | 0.5490 | train 1.00 |
| en S pre960h (ws4_gate_960h_s20261221, reused) | 0.5003 | 0.5729 | — |
| reference: verifier_116h (116h-init S, prior diagnosis) | 0.5389 | 0.5775 | D0 baseline |

D1.5 probe criterion (ed-2 ≥ +0.03, L vs S): Δ = **+0.0023** (0.5490 vs
0.5467) — NOT met (single-seed probe noise ~±0.02-0.03; the ed-1 Δ +0.0323 is
not the registered criterion and is within probe noise). Representation-level
near-miss separability does not scale with encoder size.

Reads:
- **Size ladder (primary): FLAT.** ZH disc_pvr 0.7644/0.7646/0.7645 (S/M/L,
  ±0.001-0.003); EN 0.7425→0.7430 (S→L, Δ+0.0005). 21× active params buy
  nothing measurable at fixed data/updates.
- **Init axis (secondary): weak positive at S.** ZH pre960h − random =
  +0.0034 (0.7678±0.0035 vs 0.7644±0.0013; inside combined bands → not
  significant at n=3); EN pre960h (ws4-reuse) − random = +0.0049
  (0.7474±0.0018 vs 0.7425±0.0029; |Δ| marginally exceeds the summed bands).
  Direction consistent across lineages, magnitude below the +0.01 bar;
  residual (s) and near-miss metrics do NOT improve with pretrain init.
- **Resolution axis (D2.5, 1 seed): no signal change, faster.** patch1 ≈
  patch3 within bands at both S (0.7660 vs 0.7644±0.0013) and L (0.7615 vs
  0.7645±0.0030); wall time DROPS (S 170.8 vs 186.6s; L 195.4 vs 260.2s) —
  3× tokens/step improves GPU utilization at batch 8 (the GPU was
  latency/overhead-bound, not compute-bound).
- **Track B (VRAM regime): verdict robust.** L b512×62 (31,744 samples,
  77.4GB VRAM = 79% saturation): disc_pvr 0.7663 inside the Track-A band;
  2.5× faster wall time. The batch/steps regime does not change the L
  conclusion. M b1024 hits a window-masking guard (documented boundary).

### 6.3c Cross-TTS guard (follow-up 3, 2026-12-28 — from EXISTING gate2 artifacts, no new runs)

`calibration.separation_cross_tts` / `separation_train_voices` (pooled-σ
separation on the held-out-TTS slice vs the train-voice slice), 3-seed
mean±std:

| group | sep cross-TTS | sep train-voices |
|-------|---------------|------------------|
| zh S random | 0.0657±0.0926 | 0.1111±0.0450 |
| zh M random | 0.1188±0.2327 | 0.0919±0.0321 |
| zh L random | 0.1960±0.0451 | 0.0263±0.0279 |
| en S random | 0.1224±0.0734 | 0.0998±0.0580 |
| en L random | 0.2106±0.0952 | 0.0721±0.0449 |
| zh S pre960h | 0.0729±0.0801 | 0.0642±0.1568 |
| en S pre960h (ws4-reuse) | 0.1303±0.0968 | 0.0312±0.0361 |

**Descriptive, not inferential**: every guard value above is a 3-seed
(n=3) mean±std — quote n and std alongside any guard claim; per-seed stds
(±0.05–0.23) dwarf the size trend, so this is a nuisance-leakage flag,
not a powered test.

**Pattern (consistent across BOTH lineages):** cross-TTS-slice separation
GROWS with encoder size (ZH 0.066→0.119→0.196; EN 0.122→0.211) while
train-voice separation is flat-to-shrinking (ZH 0.111→0.092→0.026). Read:
larger encoders increasingly exploit TTS/speaker-identity mismatch as a
presence proxy — on held-out voices the score gap widens, but on train voices
(where the leakage channel is unavailable) it does not. This corroborates
representation agent B's independent probe-battery finding (speaker-holdout
probe AUC 0.65-0.73 → 0.73-0.79 → 0.79-0.81 with size; content capture flat)
from the verifier side: **"scale buys leakage, not content."** Honest
caveats: absolute separations are small (≤0.21σ, far below the 2σ criterion)
and per-seed noise is large (±0.05-0.23); the signal is the consistent
direction across lineages and slices, matching B's probes — not a strong
standalone result. Folded into the D1.5 narrative (§6.5): the plateau is a
leakage-accumulating plateau, which is why the content-capture criteria
(disc/probe) are the registered ones and why scale is not a free lever.

### 6.4 Scaling curves

`outputs/experiments/wsd_scaling_curves.{json,md}` (auto-generated by
`experiments/wsd_analyze.py`; regenerated after phase 2).

### 6.5 Verdict vs D1.5

**VERDICT: HOLDS — via the registered harness OR-branch, with single-seed
caveats (updated 2026-12-28 ~07:05 UTC after the overnight L-cell harness
completion; the earlier same-day call was PLATEAU while the harness criterion
was unevaluated).**

Registered structure: HOLDS = (disc ≥ +0.01 OR harness ≥ +0.005 OR probe ed-2
≥ +0.03) AND ECE iso < 0.05 AND no ModeA regression.

- **harness AUC L−S Δ = +0.0226** (jepa_utt_n100: 0.9935 vs 0.9709,
  §6.6) — criterion ≥ +0.005 **MET**. Gates: ECE iso L 0.0422 (gate2, 3-seed)
  and 0.0272 (harness cell) both < 0.05 ✓; ModeA Δ −0.0068 no regression ✓.
- **Evidence-quality caveats (why this is not an unqualified win):**
  (a) the harness cells are SINGLE checkpoint/seed per size — no CI; the
  measured same-seed protocol noise (p1 0.9749 vs ladder-S 0.9709, both
  seed-20261221 runs) is ±0.004, so +0.0226 is ~5× that noise but formally
  unreplicated. Recommendation: replicate the harness cells at 3 seeds before
  productizing the claim. (b) The 3-seed ITEM-level gate2 evidence is flat
  (disc Δ +0.0001; probe ed-2 Δ +0.0023; s Δ −0.0116 — both registered
  branches unmet). The gain lives at the utterance-aggregated gate level
  (n100 bias-candidate setting), not in item-level discrimination: L sharpens
  the score distribution enough that the strict 1% FPR rule becomes FEASIBLE
  (tie mass drops below target; S-cell needed rank fallback) and calibration
  improves (ECE iso 0.0531→0.0272; ECE platt regresses 0.0735→0.0999, as-is).
  (c) The cross-TTS guard (§6.3c) still says nuisance capture grows with
  size — the harness gain is a calibration/gating effect, NOT a ModeB content
  gain.
- disc p-vs-rest L−S Δ = **+0.0001** (0.7645±0.0030 vs 0.7644±0.0013) —
  criterion ≥ +0.01 NOT met; |Δ| well inside 3-seed bands. EN replication
  agrees: Δ = +0.0005 (0.7430±0.0035 vs 0.7425±0.0029).
- D1 probe ed-2 L−S Δ = **+0.0023** (§6.3b) — criterion ≥ +0.03 NOT met.
- s p-vs-rest L−S Δ = −0.0116 (within bands; residual ModeB stays at the
  information-theoretic boundary — ed-1 acoustic identity, §5 honest scope).
- Init axis (secondary): 960h pretrain at S gives disc Δ = +0.0034 ZH
  (0.7678±0.0035 vs 0.7644±0.0013; inside combined bands → not significant
  at n=3) and +0.0049 EN (0.7474±0.0018 ws4-reuse vs 0.7425±0.0029; marginally
  exceeds summed bands). Direction consistent, magnitude below the +0.01 bar;
  residual/near-miss metrics do NOT improve with pretrain init.
  **Size×init interaction (overnight, §9): S +0.0034 → M +0.0015 → L −0.0037
  (ZH disc, 3-seed bands all overlapping) — monotone decline; the 960h data
  does NOT help more at larger sizes (opposite direction, suggestive not
  conclusive at n=3).** L-pre960h side effects as-is: ECE iso improves
  (0.0292 vs 0.0422), sep_cross_tts lower (0.126 vs 0.196, noisy).
- Track B robustness: L at 79% VRAM saturation (b512×62) lands inside the
  Track-A band (0.7663) — the gate2 verdict does not depend on the
  batch/steps regime.
- **Cross-TTS guard (§6.3c): the item-level gate2 flatness is a
  leakage-accumulating plateau.**
  Cross-TTS-slice separation grows with size in both lineages (ZH
  0.066→0.119→0.196; EN 0.122→0.211) while train-voice separation shrinks
  (ZH 0.111→0.026) — larger encoders increasingly read TTS/speaker-identity
  mismatch as a presence proxy. Scale is not a free lever: content capture
  (the registered criteria) is flat while nuisance capture grows.
- **Cross-reference to representation agent B (D3.2/D3.3 findings):** B's
  attribution shows the disc head is effectively a **z_W-only acoustic
  presence detector** (e_h interactions ≈0 saliency; z_W occlusion collapses
  to chance), and B's anchor analysis shows **anchor capacity does not move
  gate metrics** (grounding shapes utilization structure only). Together with
  §6.3/§6.3c these bound what scale could fix: (1) the plateau is NOT
  explained by anchor capacity — the anchor knob is inert on gate metrics at
  every size; (2) the head's z_W-only reliance means a bigger encoder only
  changes what z_W carries — and per §6.3c/B's speaker probes, what extra
  capacity buys is nuisance (speaker/TTS identity), not the ed-1+ near-miss
  content signal that ModeB's information-theoretic boundary blocks. The
  scaling verdict (PLATEAU) and the representation diagnosis are mutually
  consistent.

### 6.6 Harness gate re-score results (D1.4c; ZH, seed 20261221, fresh tags)

| gate | baseline (verifier_zh_p1, tag v2zh) | ladder S seed1 (wsdS1) | ladder L seed1 (wsdL1) |
|------|-------------------------------------|------------------------|------------------------|
| jepa_utt_n100 AUC | 0.9749 | 0.9709 | **0.9935** |
| jepa_utt_n100 FPR@95T | 0.1125 | 0.1050 | **0.0350** |
| jepa_utt_n100 ECE iso | 0.0466 | 0.0531 | **0.0272** |
| jepa_utt_n100 ECE platt | 0.0719 | 0.0735 | 0.0999 (regressed — as-is) |
| jepa_utt_n0 AUC | 0.9645 | 0.9645 | 0.9645 |
| car_utt_n100 AUC | 0.5469 | 0.5469 | 0.5469 (CAR checkpoint-independent ✓) |
| jepa_word AUC | 0.7572 | 0.7572 | 0.7572 |
| strict 1% FPR rule at n100 | tie-mass pathology family | INFEASIBLE (tie mass 0.035 > target → rank fallback, overshoot +0.025, as-is) | **FEASIBLE** (no fallback line in gate-eval log — tie mass dropped below target) |

**L-cell completion (overnight, parent override)**: the wsdL1 chain ran
02:43→07:00 UTC (score 116min + calscore 139min + b0 74s + calibrate 13s +
gate-eval 14s ≈ **4h17m** vs 21min for the S cell — L sliding-window scoring
is ~12× the harness cost; the original 45-min gate would have been breached
~6×, which is why the parent override was required, §9). The n0/word/car
gates come out NUMERICALLY IDENTICAL across all three checkpoints (observed
fact; the n0/word aggregation appears quantization/tie-mass-dominated at this
precision — flagged for the harness owner, mechanism not investigated here;
their per-checkpoint score caches WERE freshly computed under the new tags).
The n100 utt gate is the registered family metric and the one that moves: **L 0.9935 vs S 0.9709 (Δ +0.0226) vs old baseline
0.9749**. Same-seed protocol noise reference: p1 0.9749 vs ladder-S 0.9709
(both seed-20261221, different runs) = ±0.004 → the L gain is ~5× that
noise, single-seed (see §6.5 caveats).

Known pathology inherited from the baseline family: the strict 1% target-FPR
rule was infeasible at N=100 for S/baseline (ceiling tie mass 0.035 > target;
rank fallback reported as-is) — at L the rule is FEASIBLE (tie mass below
target; no fallback logged). The ladder S cell lands 0.0040 BELOW the old p1
checkpoint at n100 (single-checkpoint noise; p1 vs ladder-S are different
training runs despite the same seed — train_seconds differ 2×, §6.2 note).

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
   ~4h each param-scaled (compute-proxy) — out of session budget; boundary documented with
   the estimate basis (§3). ZH init axis uses the EN-data 960h encoder
   (cross-lingual; only asset that exists).
4. **D1 probe lineage**: `diagnose_modeb.py` is EN-only (EN g2p/vocab); the
   ZH ladder's near-miss separability is reported via gate2
   present-vs-nearmiss AUCs (score-level analogue). D1-probe criterion applied
   to the EN replication lineage.
5. **Harness re-score — EXECUTED (S-cell day-of, L-cell overnight)**: the
   0.9749-family gate metrics come from the `run_v2_zh.py` chain whose score
   caches are tag-keyed, but the expensive ASR first-pass hypotheses
   (`hyps_zh_*`) are shared — a fresh-tag re-score recomputes only verifier
   sliding-window scores. Measured cost: S-cell ≈ 21 min (score 537s +
   calscore 672s + b0 74s + calibrate/gate-eval ~26s); **L-cell ≈ 4h17m**
   (score 116min + calscore 139min — L windows ~12× S cost). The day-of
   abort at the 45-min gate was OVERRIDDEN by parent directive (§9); both
   cells are complete (§6.6). e2e spot (D1.4d, optional/last) skipped per
   cost — the full e2e stage requires per-seed ASR decoding chains (hours at
   this protocol scale).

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

## 9. Overnight follow-up pre-registration (parent directive 2026-12-28 ~03:00 UTC)

**Cost-gate override**: GPU1 free + window unbound per parent → the earlier
45-min harness cost gate (§7.5) and the "~4h-each M/L pretrain out of scope"
scoping (§7.3) are OVERRIDDEN by directive. Original gates retained above as
historical record; this section is the new pre-registration, written BEFORE
launch (`experiments/wsd_overnight.sh`, logs `logs/scale_*.log` family,
serial on GPU1, fail-fast per stage, independent stages continue on failure).

**Stage 1 — harness L-cell (wsdL1)**: score→calscore→b0→calibrate→gate-eval
on `verifier_scale_l__random__s20261221`, n_sweep 0,100, seed 20261221,
fresh-tag protocol identical to the S-cell (§6.6). Tie-mass/rank-fallback
behavior reported as-is (S-cell precedent: ceiling tie mass 0.035 > target →
rank fallback, overshoot +0.025). Completes the harness D1.5 criterion.
**STATUS 07:05 UTC: COMPLETE, all stages rc=0** — score 116min + calscore
139min + b0 74s + calibrate 13s + gate-eval 14s (4h17m total; L strict 1%
FPR rule FEASIBLE, no fallback). Results: §6.6; verdict flip (§6.5):
PLATEAU→HOLDS via the harness branch (Δ +0.0226, single-seed caveat).

**Stage 2/4 — M/L size-matched 960h pretrains** (`pretrain_encoder.py` +
new size flags, same wiring family as D1.2):
- Budget rule (param-scaled (compute-proxy), registered; param-count proxy,
  not measured FLOPs): total FLOPs == S 960h pretrain
  (28k steps × batch 1024 @ S per-sample cost). Trainable-param ratios vs S
  (3.192M), masked predictor PINNED to 4 layers at M/L (matches the
  verifier-side mask_pred pin; S semantics at S): M = 14.72M/3.192M = 4.61×,
  L = 86.42M/3.192M = 27.07×. steps = 28000×1024×100/(batch×ratio×100):
  M@1024 → 6,074; M@2048 → 3,037; L@256 → 4,137; L@512 → 2,068.
- Batch selection: standing VRAM directive — largest of the candidate list
  (M: 2048/1024/512; L: 512/256/128) that survives a 20-step probe
  (`--max-chunks 4096`, probes under `wsd_probe_pt_*`).
- Unchanged from the S 960h recipe: lr 3e-4 (no lr–batch coupling —
  documented deviation, same as Track B), seed 20261221, splits train,dev,
  segments_960h, win_len 32, ema 0.999, lam_k 1.0, grad_clip 1.0,
  checkpoint_every 500. Outputs: `encoder_pretrain_960h_{m,l}/`.
- Stability gate: final-step l_pred finite + anchor_entropy_frac > 0.5
  (`wsd_stability_check.py`); WARN → treat as unstable.
- Fallback (pre-registered): L infeasible (no batch survives probe) or
  unstable → M-only, boundary documented; primary ladder unaffected.
- Wall-time estimate: ~4.3h each + ~20min mel/posterior prep per run
  (basis: S 0.553 s/step @ b1024, linear in trainable-param ratio; host RAM
  ~220GB per run — 460GB available, verified pre-launch).
  **MEASURED UPDATE (07:37 UTC): the linear estimate over-stated cost ~2.3×**
  (S@b1024 was GPU-under-saturated). M probe b2048: 20 steps OK, no OOM
  (peak VRAM not captured — probe ran clean), 1.54 s/step → M main
  (3,036 steps) ≈ 78min train + ~35min npz-decompress/mel/posterior prep
  (rchar-bound ~112MB/s; RSS peaks ~180GB+, host 291GB available) → M ETA
  ≈ 09:30 UTC. Compute-match holds by construction: 3,036×2048 samples ×
  4.61× per-sample ≈ S's 28k×1024 FLOPs (exposure is 1/4.61 of S by design —
  param-scaled (compute-proxy), not sample-matched).
  **M MAIN RUN TELEMETRY (08:05 UTC): training live at 1.557 s/step
  (3,036 steps → ~79min, ETA ~09:19 UTC); peak VRAM 77.9GB = 79.5% of the
  97.9GB GPU1 (VRAM-saturation directive satisfied at b2048); l_pred
  54.96→2.98 by step 99, anchor_ent 98% — healthy; host RAM 256GB avail
  (mel 145GB + posteriors 73GB CPU-resident, same profile as the S 960h
  run).**

**Stage 2 RESULT — M size-matched 960h pretrain COMPLETE (09:20 UTC):**
rc=0; batch 2048 (probe-clean), 3,036 param-scaled (compute-proxy) steps, 79.4 min train
(+~35min prep); final stability gate PASS (step 2999: l_pred 3.03,
anchor_frac 0.969 > 0.5); artifact `encoder_pretrain_960h_m/encoder_pretrain.pt`
loads shape-exact into the M VerifierModel (verified by the init runs below).

**Stage 3 RESULT — M init-axis runs COMPLETE (09:47 UTC), 3/3 rc=0:**

| group | disc p-vs-rest | s p-vs-rest | ECE iso | sep cross-TTS |
|-------|----------------|-------------|---------|---------------|
| zh M random (n=3) | 0.7646±0.0007 | 0.5383±0.0154 | 0.0398±0.0054 | 0.1188±0.2327 |
| zh M pre960h (n=3) | 0.7661±0.0027 | 0.5264±0.0123 | 0.0345±0.0076 | 0.1415±0.1209 |
| M init effect (Δ) | **+0.0015** (within bands) | −0.0119 | −0.0053 | +0.023 (noisy metric) |

**Size×init interaction read (preliminary): no evidence the 960h data helps
MORE at larger sizes** — init effect +0.0034 (S) → +0.0015 (M), both inside
3-seed bands. Seeds: 0.7686/0.7665/0.7632. (sep_cross_tts is a very noisy
per-seed metric at all sizes — ±0.09-0.23 — do not over-read the +0.02.)
L arm pending (stage 4/5).

**Stage 3/5 — init-axis verifier runs at M/L**: 3 seeds × {size-matched
960h init}, Track A protocol (batch 8 × 4000, same M_ARGS/L_ARGS), dirs
`verifier_scale_{m,l}__pre960h__s<seed>`. Tests the size×init interaction:
does the 960h data help MORE at larger sizes? (S reference: +0.0034 ZH.)

**Stage 4 RESULT — L size-matched 960h pretrain COMPLETE (11:00 UTC):**
rc=0; probe b512 clean (npz page-cache warm from the M run → prep only
~15min vs M's ~35min cold); batch 512 (max candidate; 67.5GB = 69% VRAM —
b1024 projected (unprobed) >120GB → OOM: linear extrapolation from the
single b512 point only, never probed (probe pending, Wave 2/3)), **2,068 param-scaled (compute-proxy) steps
(= 28k×1024×100/(512×2707))**, 51.8 min train at 1.49 s/step — the
linear-ratio estimate (~4h) over-stated by ~5×, consistent with the M
correction; stability gate PASS (step 1999: l_pred 2.22, anchor_frac 0.984);
artifact `encoder_pretrain_960h_l/encoder_pretrain.pt` loads shape-exact
into the L VerifierModel (verified by stage 5 logs).

**Stage 5 RESULT — L init-axis runs COMPLETE (11:31 UTC), 3/3 rc=0.
OVERNIGHT CHAIN ALL DONE 11:31:43.**

| group (ZH) | disc p-vs-rest | disc p-vs-nm | s p-vs-rest | ECE iso | sep xTTS | train_s |
|------------|----------------|--------------|-------------|---------|----------|---------|
| zh L random (n=3)    | 0.7645±0.0030 | 0.5290±0.0059 | 0.5236±0.0026 | 0.0422±0.0066 | 0.1960±0.0451 | 260.2±54.0 |
| zh L pre960h (n=3)   | 0.7608±0.0037 | 0.5217±0.0073 | 0.5234±0.0062 | 0.0292±0.0022 | 0.1263±0.1534 | 381.1±2.0 |
| zh M pre960h (n=3)   | 0.7661±0.0027 | 0.5322±0.0055 | 0.5264±0.0123 | 0.0345±0.0076 | 0.1415±0.1209 | 308.4±1.1 |

**Size×init interaction — FINAL read (disc p-vs-rest, 960h-init − random):**
S **+0.0034** → M **+0.0015** → L **−0.0037** — a monotone decline with
encoder size; every step is inside the 3-seed bands (n=3), so the trend is
suggestive, not conclusive. **The directive's question ("does 960h data help
MORE at larger sizes?") is answered: NO — the opposite direction.** Honest
reading: at L the param-scaled (compute-proxy) pretrain (exposure = 1/27 of S's sample
count by design) buys nothing over random init — plausibly the large encoder
learns the small ZH insertion task as well from scratch, and the EN-acoustic
pretrain prior is neutral-to-mismatched at that capacity. Side observations
(as-is): L-pre960h improves ECE iso (0.0292±0.0022 vs 0.0422±0.0066) and
lowers sep_cross_tts (0.126 vs 0.196, noisy metric); the pre960h verifier
runs trained SLOWER than their random counterparts (M 308 vs 200s; L 381 vs
260s — likely GPU thermal/clock state after hours of continuous overnight
work; recorded, not investigated).

**Expected total**: ~12h serial (harness ~2.5-3h + M ~4.5h + L ~4.5-5h +
init runs ~0.5h). ACTUAL: 02:43→11:31 UTC = **8h48m** (pretrain linear
estimates over-stated ~2.3-5×; harness L-cell was the long pole at 4h17m).
Results folded into `wsd_scaling_curves.{json,md}` (init axis by size) +
notes §6.3/§6.5 + plan D1.4/D1.7/D2.2-D2.4/D2.6 annotations.

## 10. Wave-2 re-run (fixed code, logit harness) — 2026-12-28/29

Full record: `docs/FIX_wave2_harness.md`. Gate2 re-scored for all 30
checkpoints with fixed per-item windows: ZH disc AUC moves ≈ −0.007
(pre-fix batch-min truncation inflated it), EN ≈ flat; disc L−S Δ
+0.0008 (unchanged). Harness wired to `disc_logit` (strict 1% FPR
rule feasible, no rank-fallback overshoot). S-cell (wsdS1-fix):
jepa_utt_n100 AUC 0.9832 (was 0.9709). L-cell 3-seed replication
(wsdL1-s21/s22/s23): jepa_utt_n100 AUC **0.9957 ± 0.0026**,
FPR@95TPR 0.0217, ECE iso 0.0223 — Δ vs S-fix +0.0125.
**Verdict HOLDS via the harness OR-branch, now replicated across
3 seeds** (single-seed caveat resolved for the harness branch;
disc-level criteria still flat). L b1024 pretrain probe OOM-confirmed
(88.9 GiB in use, +1.76 GiB allocation failed; b512 remains the
feasible L batch). Regenerated `wsd_scaling_curves.{json,md}` with
`--harness-tag-s wsdS1-fix --harness-tag-l wsdL1-s21`.
