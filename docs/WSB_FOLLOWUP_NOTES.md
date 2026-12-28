# WS-B Follow-up Notes — Agent C wave (mid-layer readout / voice calibration / nuisance projection / hard-nm / GRL / contrast)

**Scope**: plan §5b 排程 Phase 0 (Agent C items) + Phase 1 (Agent C retraining items),
user-approved 2026-12-28. Evidence base: `docs/WSB_REPRESENTATION_NOTES.md` (B),
`docs/WSB_SCALING_NOTES.md` (A). Plan file: READ-ONLY (never edited by this wave).
**Date**: 2026-12-28. **Owner**: Agent C (WS-D follow-up subagent).
**Server**: `apoman@192.168.39.171:~/JEPA-Bias`; artifacts gitignored under
`outputs/experiments/wsb_followup/`; logs `logs/followup_*.log`.
**Scripts (committed)**: `experiments/wsb_followup_common.py` (shared extraction +
head protocol + eval), `wsb_followup_midlayer.py`, `wsb_followup_voicecal.py`,
`wsb_followup_projection.py`, `wsb_followup_hardnm.py`, `wsb_followup_grl.py`,
`wsb_followup_contrast.py`.

---

## 0. TL;DR

1. **Task 1 (mid-layer readout) — NOT ADOPTED.** B's layer map is real at
   the LINEAR-PROBE level (L: mid 0.732 vs last-layer 0.692, +0.040
   reproduced) but the production-architecture disc head retrained per layer
   is layer-robust: mid−final ≤ +0.003 at S/M/L (< +0.01 decision bar).
   The e_h-interaction MLP absorbs the depth decay (head 0.758 at L12 vs
   linear probe 0.692). p-vs-nearmiss at chance at EVERY layer.
2. **Task 2 (per-voice calibration) — VALID BUT MARGINAL.** Voice mean-s
   offsets reproduced (EN 0.117 / ZH 0.119 spread). NEW finding: 31.8%/34.9%
   of gate s are EXACTLY 0 (z_clip=3 saturation in residual_normalize —
   a large part of why s-AUC is weak). Per-voice MEAN centering (E1,
   label-free, train-voices-only fit) passes all registered criteria on
   both langs (sep +0.002…+0.003, ECE iso −0.000…−0.004) but sep_cross is
   structurally invariant and the dominant voice-dependence is distribution
   SHAPE (within-voice sep varies 4-30× by voice) — not a gate lever while
   the disc head carries the gate voice-invariantly.
3. **Task 3 (nuisance-subspace projection) — FAIL on B's nuisance
   criterion, PASS on content.** Speaker/backend drops ≤0.019 (need ≥0.15)
   at every size/lang/variant; even a 100-dim ensemble-union projection
   moves speaker macro-OvR ≤0.028. The nuisance code is HIGH-DIMENSIONAL /
   diffuse — no low-rank linear subspace to remove. Content retained
   everywhere (≤0.013 drop); head retrain on projected states: no collapse.
4. **Task 4 (hard near-miss negatives) — NEGATIVE at both levels.**
   Head-only: p_nm +0.014 EN / −0.037 ZH (no movement; retention fails ZH).
   Full retrain: disc p_nm 0.4928 EN / 0.5021 ZH vs baselines 0.4967/0.5288
   — the ed-1 boundary is not moved by decoy-present negatives end-to-end
   (rep-level ed1 stratum stays chance). Confirms B D3.5 from the training
   side. Bonus finding: latent pipeline edge — a synthetic-negative window
   near the utterance end + random controls can TILE the crop (score()
   guard); augmented ZH stream hit it (1 batch × 6 cycles, skip-fixed).
5. **Task 5 (GRL adversarial speaker-invariance) — FAIL on suppression
   (both langs), content retained.** EN: speaker macro −0.010 / holdout
   +0.011 (≈no effect); ZH: directionally real but short of the ≥0.15 bar
   (holdout −0.100, backend −0.131, macro −0.046; backend drop partly the
   voice/backend confound). Presence +0.022/+0.018; disc +0.008 EN /
   −0.012 ZH (marginal). Same root cause as task 3 (diffuse nuisance
   code — a linear adversarial head erodes its easiest slice, cannot
   erase it). s-side geometry degraded (honest side effect); the
   disc-head gate path is unaffected.
6. **Task 6 (speaker-invariance contrast) — FAIL on suppression; gate +
   content at baseline.** Rebuild verified (0 structure mismatches; EN
   300/300, ZH 845/892 words multi-voice); stage-1 pair mechanics worked
   (cos_diff −0.13/−0.14) but the pull was too weak (cos_same +0.025 EN /
   −0.024 ZH vs the 0.8 target); stage-2 disc identical to baseline
   (0.7438/0.7638). Battery: speaker leakage unchanged-to-slightly-up
   (EN holdout +0.049, ZH +0.013) — stage-2 retrain freedom re-introduces
   voice dependence (shaping not locked in). NOT adopted.
7. **Cross-cutting**: every registered criterion applied honestly; the
   two positive-ish outcomes are the marginal voice calibration (task 2)
   and the negative-result confirmations themselves. The representation
   keeps nuisance (B) and no post-hoc or adversarial lever tested here
   removes it — consistent with B's core read: the HEAD is already
   voice-invariant; the representation-level nuisance code is diffuse and
   the ed-1 near-miss boundary is information-theoretic.

---

## 1. Shared machinery + pre-registrations written BEFORE any result

### 1.1 GPU coordination (project rules, applied throughout)

- `nvidia-smi` + `ps` checked before every GPU touch (logged per run).
- GPU1 shared with Agent A (wsd_overnight chain: harness L-cell ~3GB, then
  M/L 960h pretrains VRAM-saturating 40-90GB) + Agent D. GPU0 foreign: untouched.
- **Light class (≤10GB)**: frozen-encoder extraction passes, linear/MLP probes,
  head-only retrain on cached states — run when GPU1 used < 60GB. All Phase-0
  GPU work is in this class.
- **Retraining (Phase 1: tasks 4B/5/6, S-size ~2-3GB VRAM)**: interpretation
  documented + applied — the rule's ps clause ("no pretrain_encoder/wsd in ps")
  is attached to the **≥20GB retraining class**; S-size verifier retraining is
  light-class *by VRAM* (~2-3GB measured family: M probe 772MB, harness ~3GB),
  so it runs when GPU1 used < 60GB **and** no `pretrain_encoder` process is
  present (absolute clause honored); `wsd_overnight.sh`/harness presence is
  logged per run. Scripts REFUSE automatically at ≥60GB used or
  `pretrain_encoder` in ps. If Agent A's pretrains start saturating (≥60GB
  used), Phase-1 runs defer and the boundary is reported.
- No long idle sleeps: blocked → CPU/light items first, re-check later.

**Measured GPU usage this wave (all GPU1; GPU0 untouched; nvidia-smi+ps
gate-checked before every run; `pretrain_encoder` NEVER present during the
wave — Agent A stayed in harness class the whole time, Agent D ran LM/trie/
AED jobs concurrently):**

| run | VRAM | wall | notes |
|---|---|---|---|
| extraction ×5 ckpts | ~1-2GB | ~2-4 min each | frozen-encoder inference, light class |
| hardnm full EN / ZH | 260 / 290MB | 492s / 450s | ZH: 6 degenerate-batch skips |
| GRL EN / ZH (DANN) | 325 / 346MB | ~12 / ~16 min | incl. post-hoc extract+battery |
| contrast finetune EN / ZH | ~1GB class | ~6 min each | encoder-only, batch 64 |
| stage-2 EN / ZH | 258 / 280MB | 376s / 368s | production recipe + init |
| stage-2 post-hoc ×2 | ~1GB | ~5 min each | d3 extract + quick battery |

GPU1 used-memory during the wave ranged 6.8-56.6GB (peaks: Agent D's AED
job 31.9GB + harness 11.4GB + my runs); my peak concurrent contribution
≈3GB; the 60GB light-class ceiling was never hit and the chain's gates
never fired. Logs: `logs/followup_*.log`.

### 1.2 Shared extraction (`wsb_followup_common.py`)

Per registered checkpoint (en_p1, zh_p1, scale_s21, scale_m21, scale_l21):

- **Train production pass**: EXACT reproduction of `build_training_batches`
  (include_negatives=True, seed 20261221: record order, shuffle, per-chunk
  negative-window RNG `seed+90000+b`, collate RNG `seed+500+b`, batch 8) →
  saved `s` values are the production ones (task 2 input).
- **Near-miss-anchor pass** (task 4): inserted+nm items re-anchored at the
  recorded `nm_span_s` (decoy occurrence start; window re-estimated from the
  QUERY word's phoneme count exactly as gate near-miss scoring does), own
  deterministic order (seed+70000), batch 32.
- **Gate pass**: d3_extract protocol (batch 32, rng 11+77+b).
- Per item: truncation-aware per-layer window pools `z_L = mean(clean_L[s :
  s+win_len])` with `win_len` = score()'s batch-min window (final-layer pool
  ≡ score()'s `z_w_pooled`; sanity asserted in-script, target max|diff| ~1e-6)
  + exact score() blocks (`e_h_pos`, `e_h_nm`, `s`, `disc_logit`).

### 1.3 Shared disc-head retrain protocol (tasks 1/3/4)

Production head architecture `MLP([z_L, e_pos, e_nm, e_pos−e_nm] → 256 → 1)`,
raw (unstandardized) states, Adam lr 1e-3 wd 1e-4, batch 256, 100 epochs,
seed 0, production label semantics. **Frozen encoder** — an MLP retrain on
cached states, not a joint retrain. The final-layer head under this protocol
is the in-protocol baseline for every comparison; its AUC vs the production
joint-trained disc AUC (EN 0.744 / ZH 0.7637) is the protocol sanity check.

### 1.4 Noise conventions

B's conventions carry over: deltas ≤0.01 = noise; probe jitter ±0.01
(unseeded torch init); single seeds for head retrain protocol (fixed seed 0,
shared across variants → paired comparison); 3-seed bands where cited.

---

## 2. Task 1 — MID-LAYER READOUT (Phase 0)

**Motivation** (B §5): at M/L the presence signal peaks mid-layer (0.72-0.73)
while the last layer — which the disc head reads — decays (0.69-0.73).

**Pre-registered design**:
- A) *probe-swap* (CPU, existing d3 npz): per-layer battery probes
  (50/50 seed-0 split, perm null 5) for presence p-vs-rest AND p-vs-nearmiss
  (present+nearmiss subset) at S/M/L → layer map extension.
- B) *head retrain* (shared protocol §1.3): retrain the head on EVERY layer's
  pooled states (production labels only), gate-evaluate p-vs-rest /
  p-vs-nearmiss / voice slices / FPR@95TPR. Final-layer head = in-protocol
  baseline.
- **Decision rule**: a mid layer "wins" at a size when head-retrained
  p-vs-rest ≥ final-layer head + 0.01 (noise band).
- "Spot harness" interpretation: the gate2 metric family on the modified head
  (AUC/sep/ECE/FPR operating points). The full ASR harness chain reads
  checkpoints through `score()` (last-layer z_W) — a head-only layer swap is
  not harness-compatible without score() rewiring; flagged for parent/D3.6 if
  a mid layer wins materially.

**Results (1A probe-swap, CPU, existing d3 npz — test AUC, perm null ≈0.48-0.50):**

p-vs-rest by layer (final layer bold; mid = any non-final):

| ckpt (lang/size) | embed | L1 | L2 | L3 | L4 | L5 | L6 | ... | L12 | best mid | mid−final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| en_p1 (EN/S) | 0.731 | 0.739 | **0.743** | 0.743 | **0.739** | — | — | — | — | L2 0.743 | +0.003 |
| zh_p1 (ZH/S) | 0.730 | 0.730 | 0.727 | 0.729 | **0.731** | — | — | — | — | embed 0.730 | −0.001 |
| scale_s21 (ZH/S) | 0.732 | 0.728 | 0.727 | 0.728 | **0.730** | — | — | — | — | embed 0.732 | +0.002 |
| scale_m21 (ZH/M) | 0.718 | 0.721 | 0.728 | 0.730 | **0.731** | 0.730 | **0.724** | — | — | L4 0.731 | +0.007 |
| scale_l21 (ZH/L) | 0.722 | 0.724 | 0.726 | 0.729 | **0.732** | 0.730 | 0.728 | 0.721→0.701 (L7-L10) | **0.692** | L4 0.732 | **+0.040** |

- **S**: flat in depth (final ≈ best mid; deltas ≤0.003 = noise) — B's "S
  shallow enough that L4 ≈ best" reproduced.
- **M**: mid ≥ final (+0.007, below the 0.01 decision threshold).
- **L**: mid-layer WIN +0.040 (L4 0.732 vs L12 0.692) — B §5 reproduced;
  the train-AUC gradient (0.86 embed → 0.99 L12, test falling) is the
  memorization signature per layer.
- **p-vs-nearmiss by layer: chance everywhere** (0.46-0.54 all ckpts/layers;
  train AUCs 0.78-1.0 = overfitting) — B's D3.5 ed-1 boundary holds at
  every layer; no layer hides near-miss signal.

**Results (1B head retrain — shared §1.3 protocol, production labels; gate p-vs-rest / p-vs-nearmiss test AUC):**

| ckpt (size) | embed | L1 | L2 | L3 | L4 | L5 | L6 | L7-L11 | L12 (final) | best mid | mid−final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| en_p1 (S) | 0.7446 | 0.7450 | 0.7451 | 0.7458 | **0.7451** | — | — | — | — | L3 | +0.001 |
| zh_p1 (S) | 0.7606 | 0.7607 | 0.7621 | 0.7627 | **0.7627** | — | — | — | — | L3/L4 | 0.000 |
| scale_s21 (S) | 0.7607 | 0.7609 | 0.7619 | 0.7629 | **0.7616** | — | — | — | — | L3 | +0.001 |
| scale_m21 (M) | 0.7611 | 0.7603 | 0.7611 | 0.7616 | 0.7620 | 0.7614 | **0.7611** | — | — | L4 | +0.001 |
| scale_l21 (L) | 0.7601 | 0.7601 | 0.7598 | 0.7600 | 0.7600 | 0.7606 | 0.7599 | 0.7606→0.7584 | **0.7579** | L5 | +0.003 |

- **Protocol sanity**: final-layer head ≈ production joint-trained disc AUC
  at every size (EN 0.7451 vs 0.744; zh_p1 0.7627 vs 0.7637; M ladder 0.7611
  vs 0.7646; L ladder 0.7579 vs 0.7645 — gaps ≤0.007) → the frozen-state
  head protocol is a valid in-protocol baseline.
- **p-vs-nearmiss: chance (0.50-0.53) at EVERY layer and size** — the ed-1
  boundary is layer-independent (reproduces production 0.4967/0.5288).
- **The probe-level mid-layer advantage does NOT transfer to the head**:
  mid−final ≤ +0.003 everywhere (decision threshold +0.01 → NO WIN at any
  size). Mechanism read: the L linear probe falls 0.732→0.692 (mid→final)
  but the MLP head reads 0.760→0.758 — head capacity (+ e_h blocks, + 3000
  full-train-set training vs the probe's 900-item train half) absorbs the
  depth decay. Consistent with B's attribution (the decision rides on z_W;
  an MLP extracts more from z_W than a linear probe).
- Mild monotone depth decay visible at L only (0.7606 L5 → 0.7579 L12,
  −0.003) — same direction as B's probe map, ~13× smaller at head level.

**Results (1B head retrain)**: (see table above)

**Verdict (task 1)**: **MID-LAYER READOUT NOT ADOPTED.** The B layer map is
real at the linear-probe level (L: mid 0.732 vs final 0.692, reproduced
here +0.040) but the disc head — production architecture, retrained per
layer under an identical protocol — is layer-robust: no mid layer beats the
final layer by the registered +0.01 at S, M, or L. The e_h-interaction MLP
head already recovers the presence signal the deep linear readout loses.
No harness/production change recommended; the mid-layer finding stays a
representation-level (probe) observation for RC1/D3.6.

---

## 3. Task 2 — PER-VOICE CALIBRATION for s-offsets (Phase 0)

**Motivation** (B §2.4/§7.1): Mode-B s carries voice-dependent offsets
(±0.06-0.11 mean-s variation by voice) while the gate threshold/calibration
is global → per-voice FPR drift risk.

**Pre-registered design** (written before applying any correction):
- *Quantify*: per-voice mean/median s on gate (overall + per class) from the
  d3 npz; per-voice s on inserted TRAIN items (production s at pos anchor);
  per-voice disc AUC (invariance) + within-voice s separation.
- *Estimators* (label-free unless noted; fit on TRAIN voices only):
  - **E1 (primary)**: off(v) = median{s : gate items, voice v, NOT cross_tts}
    (all classes; no labels used).
  - **E2 (sensitivity)**: off(v) = median{s : gate items, voice v, NOT
    cross_tts, class ∈ {absent, nearmiss}} (train-voice labels).
  - **E3 (sensitivity, gate-independent)**: off(v) = median{s : inserted
    train items, voice v} (zero gate data in the fit).
- *Holdout handling* (both label-safe; the delta isolates holdout-offset
  value): **V-STRICT** — fit never sees holdout data; holdout voice gets
  off = median of train-voice offsets (default centering). **V-TRANS**
  (transductive) — holdout offset from its OWN UNLABELLED gate s (median
  over all its items, class-blind; uses holdout FEATURES, never labels).
- `s_cal = s − off(v) + median(off)`.
- **Criteria**: (1) per-voice median-s spread shrinks; (2) separation
  maintained or improved (overall AND cross-TTS slice); (3) ECE (iso+platt,
  calibrate_and_report half-split seed 7) not worse (+0.005 tol); (4) disc
  AUC unchanged by construction (sanity). Verdict "correction helps" =
  all of 1-3. Honest negatives reportable.

**Results — quantification (gate d3 npz + train extraction; EN p1 / ZH p1):**
- Per-voice mean-s offsets REPRODUCED: EN spread 0.117 (lessac −0.112 … ryan
  +0.005), ZH 0.119 (huayan −0.074 … Yunjian +0.045) — B's ±0.06-0.11.
- **NEW finding — s==0 point mass**: 31.8% (EN) / 34.9% (ZH) of gate s
  values are EXACTLY 0 (present 43.7% / nearmiss 46.2% / absent 5.5% EN).
  Mechanism (verified in code): `residual_normalize` z_clip=3.0 — when the
  control-residual std is small, z_a and z_nm saturate at the SAME clip
  bound → s = 0 exactly. Consequences: (a) per-voice MEDIANs collapse to 0
  (pre-registered estimators switched to MEAN — revision documented in the
  script docstring, made before any correction was applied); (b) this
  saturation is a large part of why Mode-B s is weak (AUC 0.53-0.55) and
  consistent with B's "residual gap ~0.03, noise 0.27".
- Within-voice s separation varies 4-30× BY VOICE (EN: amy 0.320 / danny
  0.337 / joe 0.208 / lessac 0.078 / ryan 0.093; ZH: huayan 0.335 /
  Yunyang 0.246 / Yunxi 0.190 / **Yunjian 0.041 / Xiaoxiao 0.010**) → the
  voice-dependence of s is DISTRIBUTIONAL (scale/shape), not just location.
- Per-voice disc AUC (invariance check, reproduces B): EN 0.719-0.792
  (holdout joe 0.7445), ZH 0.750-0.795 (holdout Yunjian 0.7947).
- Inserted-train per-voice s means: EN 0.227-0.420, ZH 0.261-0.396.

**Results — correction (E1 primary; sep in pooled-σ units; ECE half-split seed 7):**

| variant | mean-spread | sep_all | sep_train_voices | sep_cross | ECE iso | ECE platt |
|---|---|---|---|---|---|---|
| EN raw | 0.117 | 0.1985 | 0.1971 | 0.2081 | 0.0450 | 0.0316 |
| EN E1_V-STRICT | 0.013 | 0.2008 | 0.1999 | 0.2081* | 0.0448 | 0.0316 |
| EN E1_V-TRANS | 0.000 | 0.2012 | 0.1999 | 0.2081* | 0.0448 | 0.0316 |
| EN E3_V-STRICT | 0.076 | 0.2017 | 0.2010 | 0.2081* | 0.0418 | 0.0356 |
| ZH raw | 0.119 | 0.1674 | 0.1988 | 0.0407 | 0.0489 | 0.0326 |
| ZH E1_V-STRICT | 0.054 | 0.1692 | 0.2012 | 0.0407* | 0.0453 | 0.0328 |
| ZH E1_V-TRANS | 0.000 | 0.1676 | 0.2012 | 0.0407* | 0.0457 | 0.0328 |
| ZH E3_V-STRICT | 0.102 | 0.1682 | 0.1998 | 0.0407* | 0.0457 | 0.0328 |

\* sep_cross_tts is STRUCTURALLY invariant under a single-holdout-voice
constant shift (both slice means move equally) — the informative slices
are sep_all / sep_train_voices. E3_V-TRANS is ill-posed by construction
(insertion-scale offsets 0.23-0.42 mixed with gate-scale holdout estimate
→ spread 0.39-0.41, fails); reported as-is.

**Verdicts (registered criteria: spread shrinks / sep maintained / ECE not
worse)**: E1 (primary) PASSES both langs × both holdout variants; E2 and
E3_V-STRICT pass; E3_V-TRANS fails (ill-posed). Effect sizes are SMALL and
consistent (sep_all +0.002…+0.003, sep_train +0.003…+0.004, ECE iso
−0.000…−0.004).

**Verdict (task 2)**: **PER-VOICE MEAN CENTERING (E1, label-free, train
voices only) is valid but marginal.** Offsets removed by construction;
sep/ECE marginally improved on both langs; criteria pass. Three honest
caveats keep this second-order: (1) sep_cross is structurally invariant
(single holdout voice = constant shift); (2) the dominant voice-dependence
is the s DISTRIBUTION SHAPE (within-voice separation varies 4-30× by voice)
which no location shift fixes; (3) the disc head — which carries the gate —
is already voice-invariant (B), so s-calibration only matters if s-based
gating is ever adopted. Deployable as a cheap post-hoc step; not a gate
lever. The s==0 saturation finding is the more actionable output (Mode-B s
itself.

---

## 4. Task 3 — NUISANCE-SUBSPACE PROJECTION (Phase 0, post-hoc, no retrain)

**Motivation** (B §7.2, cheapest-first): project out the top nuisance
directions from the probe weights; B's criteria decide pass/fail.

**Pre-registered design**:
- Features: B's d3 npz `win_L4` (disc-head space) + `disc_zw` (exact score()
  z_W, for the head retrain).
- Directions: battery-protocol probes (50/50 seed-0 split, standardize on
  train half, Adam lr1e-2 wd1e-4 400ep) on the TRAIN half — speaker 5-class
  softmax rows, cross-TTS binary, backend binary (ZH; EN all-piper n/a),
  SNR-proxy regression (fit in the win space — weaker there than utt, noted);
  weight rows → raw space (w/sd), SVD row-space orthonormalization
  (rank-truncated 1e-8).
- Variants: **P_spk** (speaker rows), **P_full** (speaker+cross+backend+SNR;
  primary), **P_seg** (P_full + segment-identity top-40 rows; DIAGNOSTIC —
  segment identity conflates speaker+channel+content per B §1.3).
- Re-probe: full protocol refit on PROJECTED train half → test half.
  Content = presence p-vs-rest, word-id macro-OvR, phoneme mean AUC.
  Nuisance = speaker macro-OvR (primary), backend binary (ZH), cross-TTS
  binary, SNR ρ.
- **B's criteria (pass/fail)**: content probes degrade ≤ 0.02 AUC; nuisance
  probes degrade ≥ 0.15 AUC (primary: speaker macro-OvR; + backend ZH).
- Gate impact: head retrain (§1.3) on projected final-layer states (wsb
  extraction; directions fit in disc_zw space) vs unprojected head retrain —
  collapse > 0.02 p-vs-rest = content rode the projected subspace.

**Results (test-half AUC drops, baseline − projected; same protocol/split;
probe jitter ±0.01 per B — drops are within-protocol consistent):**

| ckpt (size) | variant (rank) | content max drop (≤0.02?) | nuisance min drop (≥0.15?) | verdict |
|---|---|---|---|---|
| en_p1 (S) | P_spk (5) | 0.0021 ✓ | 0.0099 ✗ | FAIL |
| en_p1 (S) | P_full (7) | 0.0040 ✓ | 0.0094 ✗ | FAIL |
| en_p1 (S) | P_seg diag (47) | 0.0109 ✓ | 0.0162 ✗ | FAIL |
| zh_p1 (S) | P_spk (5) | 0.0037 ✓ | 0.0036 ✗ | FAIL |
| zh_p1 (S) | P_full (8) | 0.0081 ✓ | 0.0067 ✗ | FAIL |
| zh_p1 (S) | P_seg diag (48) | 0.0117 ✓ | 0.0087 ✗ | FAIL |
| scale_m21 (M) | P_spk / P_full / P_seg | ≤0.0061 ✓ | ≤0.0095 ✗ (backend drops NEGATIVE) | FAIL |
| scale_l21 (L) | P_spk / P_full / P_seg | ≤0.0133 ✓ | ≤0.0110 ✗ | FAIL |

Per-probe detail: speaker macro-OvR drops ≤0.019 everywhere; backend drops
≤0.009 (ZH); speaker-holdout binary ≤0.017; SNR-ρ drops up to 0.096 (EN
P_seg) — still <0.15; several nuisance drops are NEGATIVE at M (refit
probes recover the signal in remaining dims). Content side: presence
drops ≤0.013, word-id ≤0.013, phoneme ≤0.012 — the ≤0.02 content criterion
PASSES at every size/variant.

**Gate impact (head retrain on projected final-layer states, §1.3
protocol)**: no collapse — p-vs-rest EN 0.7451→0.7454, ZH 0.7627→0.7633,
M 0.7609→0.7616, L 0.7579→0.7581 (p-vs-nearmiss unchanged ≈chance).
Content does not ride the projected subspaces.

**Diagnostic (rank sweep, bootstrap speaker-probe ensemble union):**
even projecting the UNION of 20 bootstrap speaker-probe direction sets —
rank 25 → 100 (52% of the 192 dims at S) — moves speaker macro-OvR by only
0.0085→0.0189 (EN) / 0.0176→0.0275 (ZH), while presence IMPROVES
(pres_drop negative: −0.027…−0.009). The nuisance signal is genuinely
high-dimensional/diffuse: no low-rank linear subspace to remove. B's
≥0.15 nuisance criterion is unreachable by projection at any rank.

**Verdict (task 3)**: **FAIL on B's nuisance criterion; content criterion
passes.** Low-rank linear post-hoc projection of the top probe-weight
nuisance directions does NOT remove speaker/backend leakage (drops ≤0.02
vs the registered ≥0.15) at any size/lang/variant — the nuisance signal in
the window pool is HIGH-DIMENSIONAL/diffuse: refit probes simply find
equivalent directions in the remaining dims (several M drops are negative).
Even the 47-48-dim segment-identity subspace (25% of S dims) moves speaker
macro-OvR by ≤0.019. Combined with B's finding that the disc head is
already voice-invariant, this closes the "cheap representation surgery"
branch: nuisance suppression needs either a training-signal intervention
(GRL/contrast, tasks 5-6) or is not actionable at the representation level.

---

## 5. Task 4 — HARD NEAR-MISS NEGATIVES through the disc head (Phase 0 head-only / Phase 1 full)

**Motivation** (B §7.1, priority-2): attribution shows the disc head is a
z_W-only presence detector with dead e_h blocks; the head NEVER sees
near-miss-present audio in training (inserted items train label-1 at the pos
anchor; the decoy occurrence is never a negative candidate) → p-vs-nearmiss
at chance (0.49-0.53).

**ED-pair-confound avoidance (B §1.3) — documented per pre-reg**:
- decoy words vary per item (nm_map over the train pool; ED histogram
  reported); voices cycle over the 4 train voices; the insertion pipeline
  applies PER-ITEM speed perturbation (0.9-1.1) + SNR (5-25dB) + position +
  RIR (30%) → the same (w', voice) cached base render is never re-used
  identically in audio (residual confound reported: base renders ARE cached
  per (word, voice); sharing fraction measured). Backgrounds/crops differ
  per item.

**Pre-registered variants (head-only phase; frozen encoder, §1.3 protocol)**:
- **V0 base**: production labels (inserted=1 @pos / synthetic-absent=0).
- **V1 +hardnm** (primary): V0 ∪ hard-nm records (query w, candidate window
  anchored at the w'-decoy occurrence — exactly the gate near-miss
  construction — label 0).
- **V2 hardnm-neg** (secondary): label-1 pos records + hard-nm only
  (synthetic absent windows dropped).
- Layer: FINAL (isolates the negative-set variable). Secondary mid-layer run
  conditional on task-1 mid win ≥ +0.01 at S.
- **Criteria**: movement = V1 p-vs-nearmiss ≥ V0 + 0.05; retention = V1
  p-vs-rest ≥ V0 − 0.02. Honest negative EXPECTED per B D3.5 (ed-1 acoustic
  detail information-theoretically out of reach at representation level) —
  chance-level V1 is a reportable result.
- **Phase B (full retrain, memory-gated §1.1)**: production recipe (S, 4000
  steps, batch 8, seed 20261221, disc head, lam_disc 1.0) on the AUGMENTED
  set (original items + hard-nm duplicates with explicit presence_label=0 —
  the existing build_training_batches explicit-label path; no shared-code
  edits). Post-hoc: d3 extract + quick battery on the new checkpoint.
  Criteria: p-vs-nearmiss movement + presence retention + gate metrics not
  degraded (disc p-vs-rest ≥ baseline − 0.01). M-level only if S positive.

**Results — head-only phase (frozen encoder, §1.3 protocol; EN p1 / ZH p1,
final layer; p_rest / p_nm gate AUC):**

| ckpt | variant | n records | p_vs_rest | p_vs_nearmiss | Δp_nm vs V0 | Δp_rest vs V0 |
|---|---|---|---|---|---|---|
| en_p1 | V0 base | 3000 | 0.7451 | 0.5000 | — | — |
| en_p1 | V1 +hardnm | 4928 | 0.7420 | 0.5137 | **+0.014** | −0.003 |
| en_p1 | V2 hardnm-neg | 4350 | 0.7210 | 0.5210 | +0.021 | −0.024 |
| zh_p1 | V0 base | 3000 | 0.7627 | 0.5256 | — | — |
| zh_p1 | V1 +hardnm | 5398 | 0.7358 | 0.4882 | **−0.037** | −0.027 |
| zh_p1 | V2 hardnm-neg | 4820 | 0.7145 | 0.5004 | −0.025 | −0.048 |

Confound documentation (V1/V2 nm-negative diversity): EN 1928 hard-nm
records over ~300 decoy words × 4 voices; ZH 2398 over ~892 words × 4
voices; ED histograms + (nm_word, voice) sharing fractions in
`wsb_hardnm_heads.json`. Per-item speed perturbation (0.9-1.1) + SNR
(5-25dB) + position + RIR mean the cached base render is never re-used
identically in audio (ED-pair render confound avoided at the audio level).

**Registered criteria**: movement ≥ +0.05 p_nm; retention ≥ −0.02 p_rest.
- EN: V1 movement +0.014 (below +0.05), retention −0.003 (pass). V2
  movement +0.021 (below), retention −0.024 (FAIL).
- ZH: V1 movement −0.037 (NEGATIVE), retention −0.027 (FAIL). V2 fails both.
- Head-only verdict: **FAIL/Negative** — hard-nm negatives do not move
  p-vs-nearmiss past noise, and the shifted negative distribution costs
  presence retention (worse in ZH). Consistent with B D3.5: the ed-1
  acoustic detail the head would need is not in the representation, so the
  extra negatives only re-shape the boundary.

**Results — full-retrain phase (Phase B; production recipe 4000 steps/batch
8/seed 20261221 on the AUGMENTED set; EN done, ZH re-running after the
degenerate-batch fix below):**

EN (verifier_wsb_hardnm_en_s1, +1928 hard-nm duplicates → 4928 items,
260MB VRAM, 492s):

| metric | baseline (en_p1) | hardnm full | Δ |
|---|---|---|---|
| disc p-vs-rest | 0.7440 | 0.7423 | −0.002 (retained) |
| disc p-vs-nearmiss | 0.4967 | 0.4928 | **−0.004 (NO movement)** |
| s p-vs-rest / p-vs-nm | 0.5462 / 0.5354 | 0.5585 / 0.5533 | +0.012/+0.018 |
| battery presence win_L4 | 0.7482 | 0.7449 | −0.003 (retained) |
| battery ed1 stratum | 0.513 | 0.501 | chance (no rep-level movement) |
| battery speaker macro | 0.7963 | 0.7917 | −0.005 (untouched, expected) |
| ECE iso / platt | 0.0974 / 0.0355 | 0.0418 / 0.0556 | iso better, platt worse |
| sep all / cross / train | 0.151 / 0.232 / 0.132 | 0.135 / 0.006 / 0.162 | cross-TTS sep collapsed |

**Degenerate-batch finding (latent pipeline edge, documented deviation):**
the ZH augmented stream hit `ValueError: masked spans cover the entire
utterance` (score() geometry guard). Geometry scan (all 675 batches):
exactly 1 offending batch — a PRODUCTION non-inserted item (synthetic
negative window anchored near the utterance end: candidate (288,401) of
T=401 + 8 random controls tile the crop). The production stream never
sampled this combination; the augmentation shuffle did. Fix (deviation,
registered in-script): custom loop catches the guard and skips the
degenerate batch (counted + logged); data/seed/recipe unchanged. EN
completed pre-fix with 0 skips (results valid); ZH re-run with the fix.

ZH (verifier_wsb_hardnm_zh_s1, +2398 duplicates → 5398 items, 290MB VRAM,
450s, **6 degenerate batches skipped** — the one offending batch 370
re-encountered each cycle, exactly as the geometry scan predicted):

| metric | baseline (zh_p1) | hardnm full | Δ |
|---|---|---|---|
| disc p-vs-rest | 0.7637 | 0.7500 | −0.014 (marginal retention FAIL vs −0.01 tol) |
| disc p-vs-nearmiss | 0.5288 | 0.5021 | **−0.027 (NO movement)** |
| s p-vs-rest / p-vs-nm | 0.5336 / 0.5059 | 0.5300 / 0.4962 | ≈flat |
| battery presence win_L4 | 0.7291 | 0.7321 | +0.003 (retained) |
| battery ed0 / ed1 | 0.510 / 0.450 | 0.487 / 0.475 | chance (no movement) |
| battery speaker macro | 0.8417 | 0.8488 | +0.007 (untouched, expected) |
| ECE iso / platt | 0.0362 / 0.0428 | 0.0361 / 0.0345 | flat / better |
| sep all / cross / train | 0.171 / 0.131 / 0.182 | 0.121 / 0.128 / 0.121 | lower |

**Verdict (task 4)**: **NEGATIVE at both levels.** Head-only: no movement
(EN +0.014 / ZH −0.037 p_nm; retention fails in ZH). Full retrain: disc
p_nm 0.4928 vs baseline 0.4967 — the ed-1 near-miss boundary is NOT moved
by near-miss-present negatives, at the head level or end-to-end, and the
representation-level ed1 stratum stays at chance (0.501 vs 0.513). This
confirms B's D3.5 from the training side: the acoustic detail separating
ED-1 near-misses is not in the representation, so no negative-set
re-weighting can teach the head to reject decoys. Cross-TTS s-separation
collapse (0.232→0.006) is a secondary honest cost of the augmentation.
Recommendation stands with B's original framing: near-miss precision is
not a disc-head training-signal problem at S-size — it is the
information-theoretic ed-1 boundary (v1.5 linguistic-context pivot).

---

## 6. Task 5 — GRL ADVERSARIAL speaker-invariance (Phase 1, memory-gated)

**Pre-registered design**:
- S-size verifier retrain (production recipe, random init, 4000 steps,
  batch 8, seed 20261221) + GRL branch: `Linear(d_model → 4 train voices)`
  on mean-pooled CLEAN UTTERANCE states through gradient reversal (utt pool
  = where B measured the strongest holdout leakage).
- Nuisance target: speaker identity of the 4 TRAIN voices (holdout voice
  never in train data — encoder cannot be adversarially trained on it, and
  must not need to). EN backend GRL n/a (all-piper); ZH speaker-only
  (backend/voice confounded, B §6 caveat 8).
- λ: DANN schedule 2/(1+exp(−10p))−1 (primary); constant 0.5 (sensitivity).
- **Criteria (B's retrain criteria)**: gate not degraded (disc p-vs-rest ≥
  baseline − 0.01; EN 0.744 / ZH 0.7637); nuisance suppressed (speaker
  macro-OvR win_L4 OR holdout-binary utt_L4 drop ≥ 0.15 vs the production
  baseline battery); content retained (presence probe win_L4 drop ≤ 0.02).
- Honest negative expected: B showed the disc head is ALREADY
  voice-invariant — GRL may buy nothing at the gate.

**Results — EN (verifier_wsb_grl_en_dann; DANN λ γ=10; 4000 steps, 325MB
VRAM; baselines = en_p1 production battery + gate2):**

| metric | baseline (en_p1) | GRL EN | Δ | criterion |
|---|---|---|---|---|
| disc p-vs-rest (gate2) | 0.7440 | 0.7520 | +0.008 | not degraded ✓ |
| battery presence win_L4 | 0.7482 | **0.7697** | +0.022 | content retained ✓ |
| battery speaker macro-OvR win_L4 | 0.7963 | 0.7862 | **−0.010** | suppressed ≥0.15 ✗ |
| battery speaker-holdout utt_L4 | 0.5976 | 0.6081 | **+0.011** | suppressed ✗ |
| s p-vs-rest / sep_all | 0.5462 / 0.151 | 0.4959 / 0.013 | s-side degraded | (s weak anyway) |
| ECE iso / platt | 0.0974 / 0.0355 | 0.0355 / 0.0360 | iso better | — |

Training diagnostics: l_grl (speaker-classifier CE on the reversed pool)
starts ~2.1 (chance ln4=1.39), oscillates 1.5-4.4 with transient spikes
(37.8 at step ~500) — the adversarial head never gets far above chance on
the pool, yet the post-hoc probes show speaker identity is essentially
INTACT in the representation.

**Results — ZH (verifier_wsb_grl_zh_dann; 346MB VRAM; baselines = zh_p1
production battery + gate2):**

| metric | baseline (zh_p1) | GRL ZH | Δ | criterion |
|---|---|---|---|---|
| disc p-vs-rest (gate2) | 0.7637 | 0.7515 | −0.012 | not degraded — MARGINAL FAIL (−0.01 tol) |
| battery presence win_L4 | 0.7291 | **0.7468** | +0.018 | content retained ✓ |
| battery speaker macro-OvR win_L4 | 0.8417 | 0.7959 | **−0.046** | suppressed ≥0.15 ✗ |
| battery speaker-holdout utt_L4 | 0.6549 | 0.5553 | **−0.100** | suppressed ≥0.15 ✗ |
| battery backend utt_L4 | 0.8321 | 0.7014 | **−0.131** | (secondary — voice/backend confounded, B §6.8) |
| s p-vs-rest / sep_all | 0.5336 / 0.171 | 0.5087 / −0.025 | s-side degraded | — |
| ECE iso / platt | 0.0362 / 0.0428 | 0.0322 / 0.0325 | both better | — |

l_grl (ZH): starts ~3.1, oscillates 2.4-6.9 to the end (the 4-voice +
mixed-backend adversarial task stays harder than EN); val s-AUC decays
0.53→0.47 during training (residual geometry drift — the same s-side
side-effect as EN).

**Results — ZH**: (see table above)

**Verdict (task 5)**: **FAIL on suppression at the registered ≥0.15 bar in
BOTH langs; content retained in both.** EN: no effect (macro −0.010,
holdout +0.011). ZH: directionally real but insufficient (holdout −0.100,
backend −0.131, macro −0.046) — and the ZH backend drop is partly the
voice/backend confound (suppressing voice identity drags backend down;
B §6.8). Gate: EN disc +0.008 (pass), ZH disc −0.012 (marginal fail vs
the −0.01 tolerance). Same root cause as task 3: the nuisance code is
high-dimensional/diffuse — a linear adversarial head on one pool erodes
the easiest slice of it (ZH holdout −0.10) but cannot erase it. Honest
side effect (both langs): the s-side residual geometry degrades (sep
collapse) while the disc-head gate path is unaffected. NOT recommended for
production; the negative result + the diffuse-code diagnosis (tasks 3+5)
is the reportable outcome.

---

## 7. Task 6 — SPEAKER-INVARIANCE CONTRAST (Phase 1, memory-gated, last)

**Pre-registered design** (deviation from B's assumption documented):
- B noted same-word cross-voice pairs "exist in the train set" via the TTS
  cache — VERIFIED FALSE at item level: the builder's deterministic
  word/voice cycling (n_words % 4 == 0) pairs each word with exactly ONE
  voice (0 words with ≥2 voices, both langs). Pairs must be BUILT.
- **Stage 0 (rebuild)**: train set rebuilt with decorrelated voice
  assignment `VOICES[(i // n_words) % 4]`; identical rng(777) stream (same
  crops/words/insert-flags/pipeline seeds), cached renders (offline),
  per-item perturbation chain intact. Verified: structure identity vs the
  original + pair count > 0. Output `inserted{,_zh}/train_contrast/`.
- **Stage 1 (encoder-only contrast finetune)**: from the production
  checkpoint, batch 64, 1000 steps, lr 1e-5, seed 20261221; z = mean-pooled
  final-layer window states; PULL same-word different-voice in-batch pairs
  (margin cos 0.8), PUSH sampled different-word pairs (margin cos 0.3),
  weights 1.0; encoder params only.
- **Stage 2**: production-recipe verifier retrain from the stage-1 encoder
  (the `--pretrained-encoder` init-axis pattern of the ws4 ladder) on the
  ORIGINAL train set → comparable to the production baseline.
- **Criteria**: same as task 5 (gate not degraded / nuisance suppressed /
  content retained). Rationale for two-stage: batch-8 protocol cannot supply
  in-batch same-word pairs (300 words); stage 2 keeps protocol comparability.

**Results:**

Stage 0 (rebuild, verified): EN 3000 items, **0 structure mismatches** vs
the original (same crops/words/insert-flags), 300/300 words multi-voice
(multiplicity hist {3:23, 4:277}); ZH 0 mismatches, 845/892 words
multi-voice ({1:47, 2:285, 3:435, 4:125} — 47 single-voice words are the
block-length % 4 edge). Renderings from cache (offline).

Stage 1 (encoder-only contrast finetune, 1000 steps): EN mean 5.21
pull-pairs/step — cos_same 0.610→0.635 (pulled), cos_diff 0.544→0.414
(pushed apart, −0.13); ZH 2.08 pairs/step (892 words → sparser pairs) —
cos_same 0.624→0.600 (pull margin 0.8 unreachable for ZH syllable-scale
words; pull loss stayed 0.35-0.38), cos_diff 0.525→0.386 (push worked).

Stage 2 (production recipe from the contrast-tuned encoder, ORIGINAL train
set; 258/280MB VRAM, 376/368s):

| metric | EN baseline | EN S2 | ZH baseline | ZH S2 |
|---|---|---|---|---|
| disc p-vs-rest | 0.7440 | **0.7438** | 0.7637 | **0.7638** |
| disc p-vs-nearmiss | 0.4967 | 0.4962 | 0.5288 | 0.5285 |
| s p-vs-rest / p-vs-nm | 0.5462 / 0.5354 | 0.5558 / 0.5469 | 0.5336 / 0.5059 | 0.5479 / 0.5144 |
| ECE iso / platt | 0.0974 / 0.0355 | 0.0399 / 0.0544 | 0.0362 / 0.0428 | 0.0351 / 0.0622 |
| sep all / cross / train | 0.151 / 0.232 / 0.132 | 0.154 / −0.002 / 0.186 | 0.171 / 0.131 / 0.182 | 0.151 / 0.241 / 0.136 |

**Battery (representation-level, quick; baselines = production battery):**

| metric | EN baseline | EN S2 | ZH baseline | ZH S2 |
|---|---|---|---|---|
| presence win_L4 | 0.7482 | 0.7475 (−0.001 ✓) | 0.7291 | 0.7310 (+0.002 ✓) |
| speaker macro-OvR win_L4 | 0.7963 | 0.8015 (**+0.005**) | 0.8417 | 0.8445 (**+0.003**) |
| speaker-holdout utt_L4 | 0.5976 | 0.6461 (**+0.049**) | 0.6549 | 0.6679 (**+0.013**) |
| backend utt_L4 (ZH) | 0.8321 | n/a (EN) | — | 0.8402 (**+0.008**) |
| SNR ρ utt | 0.9202 | 0.9181 | 0.8721 | 0.8851 |
| word-id macro win_L4 (EN) | 0.8206 | 0.8239 | 0.6079 | — (quick) |

**Verdict (task 6)**: **FAIL on suppression (both langs); gate metrics and
content at baseline level.** Registered criteria: gate not degraded ✓
(disc 0.7438/0.7638 = baseline ±0.001), content retained ✓ (presence
−0.001/+0.002), nuisance suppressed ✗ (speaker drops ≈0 to slightly
POSITIVE: EN holdout +0.049, ZH +0.013 — vs ≥0.15 required). Mechanism
read, two causes: (a) stage-1 pull was too weak against the diffuse code
(cos_same target 0.8 unreachable: EN 0.610→0.635, ZH 0.624→0.600 — the
push half worked, cos_diff −0.13/−0.14); (b) **stage-2 retrain freedom** —
4000 production steps on the original (word↔voice-correlated) data let the
encoder re-acquire voice dependence; the contrast shaping is not locked
in. The two-stage design traded invariance lock-in for protocol
comparability — an honest cost of keeping stage 2 comparable to the
production baseline. NOT adopted; consistent with the tasks 3+5
diagnosis: no cheap lever tested here removes the diffuse nuisance code,
and the production disc-head gate is already voice-invariant, so nothing
is lost by not adopting any of them.

---

## 8. Honest boundaries (running list)

1. **Task-1 "spot harness" scope**: a head-only layer swap is not
   harness-compatible (the ASR harness reads checkpoints through
   `score()`, which feeds last-layer z_W). The registered "spot harness"
   was therefore evaluated as the gate2 metric family (AUC/sep/ECE/
   operating points) on the modified head. Full harness re-score would
   require score() rewiring — flagged for parent/D3.6 only if a mid layer
   had won materially (it did not).
2. **Task-2**: sep_cross_tts is structurally invariant under a
   single-holdout-voice constant shift (reported, not a correction
   failure). E3_V-TRANS is ill-posed by construction (insertion-scale
   offsets vs gate-scale holdout estimate). The s==0 point-mass finding
   (31.8%/34.9%) contaminates ALL s-based analyses in this repo,
   including B's mean_s_by_voice table (means remain valid; medians do
   not).
3. **Task-3**: projection directions are fit in the win_L4 (head) space;
   the SNR direction is fit there too (weaker signal than the utt pool
   where B's SNR headline lives) — utt-pool projection was out of the
   registered scope. P_seg is DIAGNOSTIC (segment identity conflates
   speaker+channel+content per B §1.3). Drops are within-protocol
   (baseline refit under the same split/seed); cross-run probe jitter
   ±0.01 applies.
4. **Task-4**: hard-nm duplicates reuse the original item audio (decoy
   inside) with the candidate re-anchored at the recorded decoy start —
   window END is re-estimated from the query word's phoneme count by
   collate (the 0.4 s span end in the duplicate meta is inert). EN ran
   pre-skip-fix (0 degenerate batches encountered — results valid); ZH
   re-run with the skip fix (6 skips = 1 batch × 6 cycles). Exposure
   semantics: steps fixed at 4000 (production) on a larger item pool →
   fewer epochs over the augmented set (inherent to add-negatives).
5. **Task-5**: GRL applied to the utterance pool only (where B measured
   the strongest holdout leakage); a window-pool GRL variant was not run.
   The λ-constant sensitivity arm was NOT run (budget): the DANN arm's
   suppression margin (−0.010 vs ≥0.15 needed) is far outside noise and
   l_grl stayed ≈chance throughout, so a weaker constant λ cannot plausibly
   change the verdict. EN backend GRL n/a (all-piper); ZH speaker-only
   (backend/voice confounded, B §6.8).
6. **Task-6**: stage-1 uses batch 64 (pair density — batch-8 production
   protocol cannot supply in-batch same-word pairs; deviation registered
   in-script); stage-2 retrains on the ORIGINAL train set from the
   contrast-finetuned encoder (the ws4 init-axis pattern — comparability
   with the production baseline). The rebuild changes train-audio
   renderings (voice-word decorrelation) — that is the intervention's
   data prerequisite, documented. ZH rebuild: 47/892 words remain
   single-voice (block-length % 4 edge).
7. **General**: single seed per run (paired protocols share seed 0 for
   head retrains; production seed 20261221 for full retrains); deltas
   ≤0.01 treated as noise (B convention); probe jitter ±0.01 (unseeded
   torch init); GPU1 shared with Agent A (harness class) + Agent D
   throughout this wave — every GPU run gate-checked (nvidia-smi + ps),
   VRAM logged per run (260-325MB class), GPU0 untouched, no
   pretrain_encoder process ever present during this wave's GPU work.

---

## 9. Runbook

```bash
# server (~/JEPA-Bias = /home/apoman/JEPA-Bias). Python = ~/JEPA-Bias/.venv-gpu/bin/python.
cd ~/JEPA-Bias
PY=$HOME/JEPA-Bias/.venv-gpu/bin/python

# 0) shared extraction (GPU-light, serial; check nvidia-smi/ps first)
for N in en_p1 zh_p1 scale_s21 scale_m21 scale_l21; do
  CUDA_VISIBLE_DEVICES=1 $PY experiments/wsb_followup_common.py --name $N
done   # logs/followup_extract_all.log

# 1) mid-layer readout
OMP_NUM_THREADS=4 $PY experiments/wsb_followup_midlayer.py --mode probe-swap
$PY experiments/wsb_followup_midlayer.py --mode heads        # needs step 0

# 2) per-voice calibration (CPU; needs step 0 for E3)
$PY experiments/wsb_followup_voicecal.py --names en_p1 zh_p1

# 3) nuisance-subspace projection (CPU; head retrain needs step 0)
$PY experiments/wsb_followup_projection.py --names en_p1 zh_p1 scale_m21 scale_l21

# 4) hard-nm: head-only (CPU; needs step 0) / full retrain (GPU-gated)
$PY experiments/wsb_followup_hardnm.py --mode heads --names en_p1 zh_p1
CUDA_VISIBLE_DEVICES=1 $PY experiments/wsb_followup_hardnm.py --mode full --names en_p1 zh_p1

# 5) GRL (GPU-gated)
CUDA_VISIBLE_DEVICES=1 $PY experiments/wsb_followup_grl.py --lang en
CUDA_VISIBLE_DEVICES=1 $PY experiments/wsb_followup_grl.py --lang zh

# 6) contrast (GPU-gated; stage 2 = existing trainers + --pretrained-encoder)
$PY experiments/wsb_followup_contrast.py --rebuild --lang en
CUDA_VISIBLE_DEVICES=1 $PY experiments/wsb_followup_contrast.py --finetune --lang en
# stage 2 EN:
CUDA_VISIBLE_DEVICES=1 $PY experiments/train_verifier_exp.py \
  --pretrained-encoder outputs/experiments/wsb_contrast_en_s1/encoder.pt \
  --disc-head --include-negatives --lam-disc 1.0 \
  --output-dir outputs/experiments/verifier_wsb_contrast_en_s2

# logs: logs/followup_*.log ; artifacts: outputs/experiments/wsb_followup/
```

---

## 10. Wave-1 fixes (WS-D follow-ups minors — `docs/AUDIT_ws_d_followups.md`)

Code + doc fixes only; the re-runs below are Wave 2 (not executed in
Wave 1). Changelog: `docs/FIX_followups.md`.

- **F4** (`wsb_followup_voicecal.py`): V-TRANS docstring "median" → "mean"
  (code already used `np.mean`; also V-STRICT centering / `mean_v(off)`).
- **F6** (`wsb_followup_hardnm.py`): degenerate batches are now REPAIRED —
  `repair_degenerate_batch` trims redundant control spans of the offending
  item only, keeping the batch of 8; the whole-batch skip is a last resort
  for unrepairable batches. `degenerate_batches_skipped` (and
  `degenerate_items_repaired`) are emitted unconditionally, including 0,
  in both `history.json` and the gate2 meta.
- **F1** (`wsb_followup_projection.py`): head-arm nuisance directions are
  fit on the wsb TRAIN extraction (`tr_*` pools), not on gate `disc_zw`.
  The train extraction carries no cross_tts / SNR-proxy fields, so the
  head-arm Q is speaker (+ backend, ZH) only. Re-run head arm in Wave 2.
- **F3** (`wsb_followup_voicecal.py`): E1 now fits offsets on inserted
  TRAIN items only (E3-style, label-free) and is evaluated on gate; E3 is
  kept as a legacy alias with the identical formula. Re-run in Wave 2.
- **Tests**: `tests/unit/test_ws_d_followups_wave1.py` (8 tests: docstring
  mean consistency, E1 train-only fit, degenerate-batch repair, train-fit
  direction path) — pass on CPU.
- **Incidental blocker fixed**: `experiments/d3_probe_battery.py` used
  `SEED`/`N_PERM`/`N_BOOT` in default arguments before defining them, so
  the module was unimportable (blocking voicecal/projection imports).
  Constants moved above the first use.

**Wave-2 re-run plan** (server, GPU1-gated where applicable):

1. Projection head-arm only: `wsb_followup_projection.py --names en_p1
   zh_p1 scale_m21 scale_l21` (head retrain now train-fit; compare
   head-arm AUCs against the pre-fix gate-fit values in §4).
2. Voicecal apply: `wsb_followup_voicecal.py --names en_p1 zh_p1
   --mode apply` (E1 now train-fit; expect E1 ≈ former E3_V-STRICT, not
   the former in-sample E1).
3. Hard-nm full retrain is NOT a Wave-2 requirement: the repair changes
   at most the 6 previously skipped ZH cycles; re-run only if a clean
   repaired-batch artifact is wanted (GPU-gated, same recipe).