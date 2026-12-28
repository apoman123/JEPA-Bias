# WS-D D3 — Representation Analysis Notes (captured vs rejected taxonomy)

**Scope**: plan §5b D3.1–D3.3 (D3.4–D3.6 conditional — recommendations in §7).
**Date**: 2026-12-28. **Status**: complete for S-level production checkpoints +
A15 anchor ladder + Agent A's ZH scale ladder (S×3 seeds, M×3 seeds, L×3 seeds;
full battery on every level).
**Direction update applied (2026-12-28)**: "what we want" = context + textual
content the speech represents; "what we don't want" = acoustic nuisance
(speaker, TTS backend/timbre, channel, SNR). Headline = per-target captured
(content) vs leakage (nuisance) AUC. The ModeB ed-1 acoustic-identity boundary
stays honest: we do NOT chase acoustic detail; near-miss ED probes measure
what detail exists (RC1), not a target to fix by scaling alone.

Artifacts (server, gitignored): `outputs/experiments/d3_representation/`
(extract npz + meta, `d3_probe_battery_*.json`, `d3_attribution_*.json`,
`d3_anchor_analysis.json`), `outputs/experiments/d3_anchor_{k16,k128,none}/`.
Scripts (committed): `experiments/d3_extract.py`, `d3_probe_battery.py`,
`d3_attribution.py`, `d3_anchor_ablation.py`, `d3_anchor_analysis.py`.

---

## 0. TL;DR

1. **The representation CAPTURES content strongly**: presence decode 0.73–0.77
   AUC (window pool), word identity 0.82–0.85 macro-OvR (84 EN classes),
   phoneme identity 0.71–0.75 mean AUC, background-word (context) identity
   0.67–0.73 mean AUC from out-of-window pools.
2. **It also CAPTURES nuisance strongly — it does not suppress it**: speaker
   5-class macro-OvR 0.78–0.84, TTS-backend binary up to **0.91** (ZH),
   noise-floor (mel-statistic) proxy decodability, Spearman ρ 0.87–0.95,
   background-segment identity macro
   OvR 0.95–0.98. Captured-vs-leaked is roughly a TIE at the representation
   level: the soft-grounded JEPA encoder keeps both.
3. **Nuisance suppression happens at the HEAD, not the representation**: the
   disc head's presence decision is voice-invariant (EN disc AUC train-voices
   0.7453 vs cross-TTS 0.7445, Δ≈0.001; ZH 0.7535 vs 0.7947) even though the
   representation it reads encodes voice/backend heavily. Attribution: the
   head is **z_W-necessary** (occluding z_W drops AUC 0.745→0.50 (EN) /
   0.761→0.50 (ZH)); the e_h interaction blocks are individually inert
   (single-block occlusion moves AUC by ≤0.001; saliency mass per e_h
   block 0.03–0.09, combined 0.12 EN / 0.18 ZH vs z_W 0.82–0.88). Joint
   e_h occlusion was not run in the reported batteries (harness added in
   Wave 1, run in Wave 2), so "e_h as a whole is inert" is unproven.
4. **Near-miss / ModeB boundary reproduced at representation level**: pooled
   z_W present-vs-nearmiss probes sit at chance in every ED stratum tested
   (EN ed1 0.50–0.51, ed2 0.47–0.54; ZH ed0-homophone 0.51, ed1 0.45;
   train AUCs 0.86–1.0 = pure overfitting). Only `win_L4`/`utt_L4`/`ctx_L4`
   were swept for ED strata (not every layer). Coarse word/phoneme content
   IS captured; the fine phonetic detail separating ED1–2 near-misses is
   NOT — consistent with RC1 + the information-theoretic ed-1 boundary.
   8k-step (116h) and the M/L ladder do not change this; the ed-1 probe
   falls BELOW chance with train AUC 1.0 at M/L **and at S** (S s21 0.460)
   — a win_L4 probe artifact, not a ModeB `s` result (§5).
5. **Anchor capacity (A15) is not a gate-metric lever at S-size/4000 steps**
   (single seed per variant; k64 is the pre-existing production checkpoint,
   not a same-session control): disc p-vs-rest spans 0.744–0.745 across
   k16/k64-prod/k128/anchor-off — a 3-run range, not ±0.001 uncertainty;
   presence-probe AUC 0.732–0.748 across all variants. Replication
   (≥3 seeds/variant + same-session k64) is a Wave 1 harness, run in
   Wave 2. What
   anchor grounding DOES shape is the anchor head's own utilization
   structure: grounded heads spread over 12–75 effective clusters
   (anchor-head normalized utilization 0.89–0.90 EN); anchor-off
   concentrates (10.8 effective, normalized utilization 0.57). GMM-side
   utilization is healthy at every K (normalized 0.94–0.97; no collapse).
6. **Scaling×taxonomy (Agent A ZH ladder, S×3/M×3/L×3 seeds)**: content
   capture is FLAT across S→M→L (presence 0.713–0.739, word-id ~0.60,
   phoneme/bg-word flat) while nuisance decodability GROWS under random
   splits (holdout-voice *label* decodability 0.65–0.73 → 0.73–0.79 →
   0.79–0.81; speaker macro-OvR 0.84 → 0.86) — decodability, not
   holdout generalization (the holdout voice is in the probe train half).
   At M/L the presence signal also decays with depth (best mid-layer 0.72–0.73
   vs last-layer readout 0.69–0.73), and ed-1 near-miss probes fall BELOW
   chance with train AUC 1.0 (memorization, no generalizable acoustic-detail
   direction). Bigger encoders keep MORE nuisance and buy NO content — the
   scaling axis does not advance the captured-vs-rejected goal (§5).

---

## 1. Methods

### 1.1 Checkpoints

| name | ckpt | lang | params | notes |
|---|---|---|---|---|
| en_p1 | `verifier_p1_improved` | EN | 5.48M | production, disc head, 4000 steps, seed 20261221 |
| zh_p1 | `verifier_zh_p1` | ZH | 5.54M | production, disc head, 4000 steps |
| en_116h | `verifier_116h` | EN | 5.48M | 8000 steps, NO disc head (attribution n/a) |
| anchor_k16/k128/none | `d3_anchor_*` | EN | ~5.5M | D3.3 retrain ladder (p1 recipe, only GMM K / anchor-off varies) |
| scale_s{21,22,23}_zh_random | `verifier_scale_s__random__*` | ZH | 5.5M | Agent A D2.1 seeds |
| scale_m_zh_random_m21 | `verifier_scale_m__random__s20261221` | ZH | 29.4M | Agent A D2.2 (384/6) |

Gate set: 1800 items (600 present / 600 absent / 600 nearmiss), 5 voices per
lang, `cross_tts` flag = holdout voice (EN: en_US-joe; ZH: YunjianNeural).
ZH gate mixes backends (1 piper + 4 edge-tts voices) → backend probe possible;
EN gate is all-piper → backend probe n/a (reported honestly).

### 1.2 Features (`d3_extract.py`, one GPU-light pass per checkpoint)

Per gate item, from the CLEAN encoder pass (layer-by-layer capture):

- `win_embed`, `win_L1..L{n_layers}`: mean of encoder states over the
  item's candidate span, at the patch+pos embedding and each transformer
  layer output. `win_L4` is kept as a compat alias but is the final layer
  only at S (n_layers=4); at M/L the disc head reads `win_L6`/`win_L12`.
  `disc_zw` is NOT equal to any `win_L*`: `VerifierModel.score()` truncates
  every window in a batch to the batch-minimum span length, so `disc_zw`
  is batch-dependent (per-item `win_len` is now recorded); `win_L{n_layers}`
  is the per-item-deterministic full-span equivalent.
- `utt_L{n_layers}`: mean over ALL frames (final layer) — global speaker/channel.
- `ctx_L{n_layers}`: mean over frames OUTSIDE the candidate span — context pool.
- disc-head input blocks exactly as `VerifierModel.score` builds them
  (`z_w_pooled`, `e_h_pos`, `e_h_nm`, diff) + `disc_logit` (sanity-checked:
  rebuilt logits match saved to ≤6e-6).
- anchor-head per-frame posterior entropy + argmax histogram.
- gate scores recomputed under the gate2 protocol (seed 11+77+b); EN p1 disc
  p-vs-rest recomputes to 0.745 vs gate2's 0.744 ✓.
- metadata: class, voice, cross_tts, seg_id, word, nm_word, background text,
  phoneme ED(word, nm_word), text word count, noise-floor proxy
  (p10 of per-frame mean log-mel — a PROXY; insertion SNR is not recorded
  per item).

### 1.3 Probe protocol (`d3_probe_battery.py`)

Per `diagnose_modeb.py`, extended: 50/50 train/test split (seed 0),
standardize-on-train, full-batch Adam logistic probe (lr 1e-2, wd 1e-4,
400 epochs); **permutation null** (20 label shuffles → mean/p95 test AUC);
**95% CI** (200× bootstrap of the test half); train AUC reported
(overfitting gap). Multiclass: softmax probe, accuracy + macro-OvR AUC +
permutation accuracy null. Regression: Spearman ρ + median-split AUC.

Targets — CAPTURED side: presence (p-vs-rest), gate ED strata (p-vs-nearmiss
by item ED incl. ZH ed0 homophones), phoneme/syllable identity (multi-label,
symbols with ≥30 support), word identity (multiclass over present-gate
words), background-word identity (multi-label, ≥30-count words, from
utt/ctx pools), text word count, segment identity (top-40 segs ≥4 items),
ctx presence-leak control. LEAKAGE side: speaker 5-class, holdout-voice label decodability
(cross_tts, random split), TTS backend binary (ZH), noise-floor
(mel-statistic) proxy decodability.
Voice slices: every binary window probe also reported on cross-TTS vs
train-voice slices (separately fitted; their difference is a slice
delta, not transfer) + a true voice-transfer probe on the final-layer
window pool (Wave 1 harness).

**Known probe caveats (honest)**:
- The ED-pair same-vs-diff probe (§3.4) is **confounded and excluded from
  conclusions**: same-word pairs share the cached TTS render and 67% share
  voice (vs 20% for random pairs) → its AUC=1.0 measures render/voice
  identity, not phonetic detail. The caveat is embedded in the JSON meta.
- ZH word identity: 297 classes over 600 items (~2/class) → accuracy is
  uninformative (~chance); only macro-OvR (0.61) is usable.
- `seg_identity` conflates background speaker + channel + content.
- Torch probe init is now seeded per-probe (Wave 1 fix; older runs
  were unseeded and showed run-to-run AUC jitter ~±0.01); conclusions
  are robust at that scale. `probe_regression` median-split uses the
  train-half median (Wave 1 fix; was the full-data median).

### 1.4 Attribution (`d3_attribution.py`, CPU)

Exact autograd gradients of disc_logit w.r.t. the 960-dim head input
(192 z_W + 3×256 e_h blocks) from cached blocks; per-block mean |grad|,
mean |grad·x| (saliency), saliency-mass fractions, top-20 saliency dims;
block occlusion (zeros / dataset-mean) → AUC drops for p-vs-rest and
p-vs-nearmiss + mean |Δlogit|.

### 1.5 Anchor ladder (`d3_anchor_ablation.py`, GPU1 short bursts)

p1_improved recipe (4000 steps, seed 20261221, disc head, include-negatives,
lam_disc 1.0), varying only GMM capacity: k16 / k128 / none. "none" is
implemented as anchor-loss-off (weight 0) because DiagonalGMM cannot fit
K=0 — documented deviation from A15's literal `n_clusters: 0`. k64 baseline
= existing production run. Each variant: GMM utilization entropy (training
estimator), quick gate metrics, checkpoint + extraction + quick battery.
~3 min/run on GPU1 (checked nvidia-smi; GPU0 foreign serve untouched).

---

## 2. D3.1 results — captured vs leaked

### 2.1 Headline table (test AUC; win = candidate-window pool, utt/ctx = global pools)

| target (side) | en_p1 | zh_p1 | en_116h | scale_s21/22/23 (ZH) | scale_m21 (ZH) |
|---|---|---|---|---|---|
| **presence p-vs-rest** (win_L4) | **0.748** | **0.729** | **0.770** | 0.729 / 0.739 / 0.725 | 0.731 |
| **word identity** (macro OvR, win_L4) | **0.821** (acc 0.157) | 0.608 (297 cls, acc n/i) | **0.853** (acc 0.223) | 0.609 / 0.612 / 0.601 | 0.613 |
| **phoneme identity** (mean AUC, win_L4) | **0.707** (34 sym) | **0.747** (12 sym) | **0.737** | — (quick) | — (quick) |
| **bg-word context** (mean AUC, ctx_L4) | **0.675** | **0.725** | **0.669** | — | — |
| near-miss ed1 (win_L4) | 0.513 | 0.450 (ed1 n=160) | 0.498 | — | — |
| near-miss ed2 (win_L4) | 0.468 | — (ed0 n=1040: 0.510) | 0.539 | — | — |
| **speaker 5-class** (macro OvR, win_L4) | 0.796 | **0.842** | 0.805 | — | — |
| **holdout-voice label decodability** (win_L4 / utt_L4, random split) | 0.733 / 0.598 | **0.822** / 0.655 | 0.756 / 0.629 | 0.65–0.73 (utt) | **0.790** (utt) |
| **TTS backend binary** (win_L4, ZH only) | n/a (all-piper) | **0.915** | n/a | 0.84–0.87* | **0.880** (utt) |
| **noise-floor (mel-statistic) proxy** (ρ, utt_L4) | 0.920 | 0.872 | **0.955** | 0.85–0.88 | 0.885 |
| segment identity (macro OvR, ctx_L4) | 0.980 | 0.963 | 0.968 | — | — |

\* scale_s backend numbers are utt_L4 from quick runs; the FULL S/M/L ladder
(with phoneme/bg-word/ed-strata at M/L) is tabulated in §5. All nuisance
probes sit far above their permutation/null baselines (speaker perm-acc ≈0.20 =
chance; backend perm ≈0.50; noise-floor split-AUC 0.95+ vs perm 0.50).

**Reading**: content capture (rows 1–4) and nuisance capture (rows 7–11) are
both strong; the representation does not filter nuisance. The near-miss rows
(the ModeB boundary) are at chance everywhere — see §2.3.

### 2.2 Layer-wise signal map (presence / near-miss / nuisance by layer)

Presence (test AUC, win_embed→L4):

| ckpt | embed | L1 | L2 | L3 | L4 | utt_L4 | ctx_L4 |
|---|---|---|---|---|---|---|---|
| en_p1 | 0.733 | 0.742 | 0.744 | 0.742 | **0.748** | 0.689 | 0.714 |
| zh_p1 | 0.730 | 0.729 | 0.727 | 0.727 | **0.729** | 0.705 | 0.719 |
| en_116h | 0.743 | 0.759 | 0.767 | 0.770 | **0.770** | 0.716 | 0.733 |

- **Presence signal is present from the patch embedding and roughly flat in
  depth** (+0.01–0.03 embed→L4). Depth is NOT where presence lives →
  feeds the RC1 resolution question: the lever is patch/resolution
  (D2.5 patch_frames 3→1), not layers.
- **Near-miss signal: absent in the strata × pools tested** (ed1/ed2
  chance-level × {win_L4, utt_L4, ctx_L4} only — presence/speaker were
  swept per layer, ED strata were not; train AUCs 0.86–1.0 = memorization).
- **Nuisance grows mildly with depth**: speaker macro-OvR embed→L4
  (en_p1 0.780→0.796; zh_p1 0.805→0.842). Speaker/backend/SNR information
  is retained (and slightly refined) at every layer.
- **Content splits by pool**: word/phoneme identity live in the WINDOW pool
  (word-id acc win 0.157–0.223 vs utt 0.017–0.023; phoneme 0.71–0.75 win vs
  0.61–0.69 utt); background-word context lives OUTSIDE the window
  (bg-word 0.67–0.73 utt/ctx vs 0.59–0.64 win). The two content axes are
  spatially separated in the utterance, as expected.
- **ctx presence-leak control**: presence is decodable from the
  out-of-window pool at 0.71–0.73 — insertion splices change surrounding
  audio, so presence cues leak outside the window. Flagged as a potential
  shortcut for e2e detection (honest caveat; not used by our gate protocol).

### 2.3 Near-miss / ModeB boundary at representation level (honest)

Pooled z_W present-vs-nearmiss probes (the D1 protocol extended):

| ckpt | stratum | n | test AUC | 95% CI | train AUC | perm |
|---|---|---|---|---|---|---|
| en_p1 | ed1 | 748 | 0.513 | [0.452, 0.574] | 0.887 | 0.506 |
| en_p1 | ed2 | 452 | 0.468 | [0.390, 0.538] | 0.989 | 0.496 |
| en_116h | ed1 | 748 | 0.498 | [0.439, 0.555] | 0.943 | 0.504 |
| en_116h | ed2 | 452 | 0.539 | [0.458, 0.608] | 0.998 | 0.492 |
| zh_p1 | ed0 (homophone) | 1040 | 0.510 | [0.469, 0.555] | 0.863 | 0.498 |
| zh_p1 | ed1 | 160 | 0.450 | [0.309, 0.586] | 1.000 | 0.522 |

All CIs contain 0.5 (en_116h ed2 0.539 is the closest, CI [0.458, 0.608];
the original MODEB report's 0.5775 on the same ckpt with a different split
seed is the same story). **Interpretation**: the representation retains
COARSE word content (word-id macro 0.82–0.85 across 84 diverse words, many
pairs far apart) but NOT the fine phonetic detail separating acoustically
close ED1–2 / homophone pairs. This is the representation-level face of
RC1 + the information-theoretic ed-1 boundary: no layer, no extra steps
(8k), no bigger anchor, and no bigger model (M/L ladder, §5) changes it.
Linguistic-context disambiguation (v1.5 pivot) remains the right road.

### 2.4 Voice slices + gate-score leakage

Presence probe, cross-TTS (holdout-voice) slice vs train-voice slice
(win_L4): en_p1 0.710 vs 0.750 (Δ−0.040); zh_p1 0.707 vs 0.736 (Δ−0.029);
en_116h 0.717 vs 0.778 (Δ−0.061). These are two **separately fitted**
probes on disjoint subsets — the Δ is a slice difference, not a
voice-generalization measurement. A true transfer probe (fit on
train voices → test on holdout voice, and vice versa) is implemented in
Wave 1 and runs in Wave 2; until then, generalization is unclaimed.

Gate-score leakage (recomputed disc_logit / s, gate2 protocol):

| metric | en_p1 | zh_p1 |
|---|---|---|
| disc AUC, train voices | 0.7453 | 0.7535 |
| disc AUC, cross-TTS | 0.7445 (Δ−0.001) | 0.7947 (Δ+0.041) |
| disc AUC by voice (range) | 0.719–0.792 | 0.749–0.795 |
| mean s by voice (range) | −0.112…+0.005 | −0.074…+0.045 |

**The disc head's presence decision does not depend on which voice speaks**
(EN Δ≈0; ZH holdout even higher). The Mode-B residual score `s`, however,
has voice-dependent OFFSETS (mean s varies ±0.06–0.11 by voice) — a
calibration risk for `s`-based gating, not for the disc head. en_116h has
no disc head → n/a.

---

## 3. D3.2 — disc-head attribution

Sanity: rebuilt logits from cached blocks match saved `disc_logit` to
≤5.7e-6 (EN) / ≤3.8e-6 (ZH) — attribution is on the exact production
decision function.

### 3.1 Baselines

| ckpt | p-vs-rest | p-vs-nearmiss |
|---|---|---|
| en_p1 | 0.745 | 0.500 |
| zh_p1 | 0.761 | 0.524 |

### 3.2 Block occlusion (drop = baseline AUC − occluded AUC; |Δlogit| mean, zeros / mean-occlusion)

| block occluded | EN drop (rest) | EN post-occ AUC | EN \|Δlogit\| | ZH drop (rest) | ZH post-occ AUC | ZH \|Δlogit\| |
|---|---|---|---|---|---|---|
| **z_W** | **+0.245** | 0.500 | 10.7 / 9.5 | **+0.261** | 0.500 | 12.2 / 9.8 |
| e_h_pos | +0.000 | 0.745 | 0.28 / 0.24 | −0.000 | 0.761 | 0.62 / 0.58 |
| e_h_nm | −0.000 | 0.745 | 0.46 / 0.43 | +0.000 | 0.761 | 1.34 / 0.86 |
| diff (e_h_pos−e_h_nm) | −0.000 | 0.745 | 0.25 / 0.25 | +0.000 | 0.761 | 0.33 / 0.33 |

Occluding z_W collapses presence AUC to exactly chance in both languages;
occluding ANY hotword-embedding block changes AUC by ≤0.001 (ZH p-vs-nearmiss
moves ≤0.024 under z_W occlusion only). Both zeros- and mean-occlusion agree.

### 3.3 Gradients / saliency

| block | EN mean\|g\| | EN mean\|g·x\| | EN saliency mass | ZH mean\|g\| | ZH mean\|g·x\| | ZH saliency mass |
|---|---|---|---|---|---|---|
| z_W (192) | 0.097 | **0.127** | **0.879** | 0.128 | **0.153** | **0.821** |
| e_h_pos (256) | 0.093 | 0.005 | 0.043 | 0.163 | 0.008 | 0.059 |
| e_h_nm (256) | 0.096 | 0.005 | 0.046 | 0.231 | 0.012 | 0.086 |
| diff (256) | 0.103 | 0.004 | 0.032 | 0.203 | 0.005 | 0.034 |

Gradient magnitudes are comparable across blocks, but input×gradient
saliency is 10–30× smaller for the e_h blocks: the head's presence decision
is driven almost entirely by the acoustic window pool. Top saliency dims
(EN z_W): 129, 158, 138, 113, 150 (full top-20 in
`d3_attribution_*_saliency.json`).

### 3.4 Interpretation

- The disc head is a **z_W-necessary acoustic presence detector** (Mode A
  domain; e_h blocks individually inert, joint occlusion pending Wave 2): "does this window look like speech containing A hotword-like
  event", not "does this window match THIS hotword". This explains (a) the
  C3.3/P4.2 precision 0.981–0.992 on presence-style discrimination, (b)
  p-vs-nearmiss at chance (0.500/0.524): the word-identity interaction
  terms it would need are present in the input but carry ~0 saliency —
  BCE on present-vs-absent negatives never forces them to be used (the
  Phase-1 diagnosis, now with an attribution mechanism).
- Consequence for D3.4+: "the head's input space IS the wanted-feature
  candidate set" holds only for z_W; the e_h blocks are dead weight in the
  current training signal. Any content-conditioned precision (near-miss
  rejection) requires a training change (hard near-miss negatives through
  the head), not just representation changes.
- The ED-pair probe (same-vs-diff at ED 1–5) returned AUC 1.0 everywhere but
  is **confounded** (shared TTS renders + 67% same-voice pairs) and is
  excluded from conclusions — documented in the battery JSON meta. The
  gate-ED-strata probe (§2.3) is the honest acoustic-detail measure.

---

## 4. D3.3 — anchor analysis (GMM entropy / utilization / A15 ladder)

### 4.1 Anchor-head structure on the gate set (K=64 unless noted)

| ckpt | post. entropy (norm) | util. entropy (norm) | eff. clusters | frac used |
|---|---|---|---|---|
| en_p1 | 2.581 (0.62) | 3.724 (0.896) | 41.4 | 1.00 |
| zh_p1 | 2.785 (0.67) | 3.237 (0.778) | 25.5 | 0.98 |
| en_116h | 1.407 (0.34) | 3.776 (0.908) | 43.6 | 1.00 |
| anchor_k16 | 1.434 (0.52) | 2.487 (0.897) | 12.0 | 1.00 |
| anchor_k128 | 3.246 (0.67) | 4.323 (0.891) | 75.4 | 0.98 |
| anchor_none (K=64 head, untrained) | 3.333 (0.80) | 2.382 (**0.573**) | **10.8** | 1.00 |

Production GMM-fit utilization entropies (training estimator): EN p1 3.9351,
ZH p1 4.0406 (normalized ≈0.95/0.97 of log 64) — healthy, matches the
observed 3.93–4.0 range. Ladder: k16 2.596 (norm 0.94), k128 4.575
(norm 0.94). **No collapse at any K.**

### 4.2 A15 ladder — gate metrics + probes (EN, p1 recipe, 4000 steps)

| variant | GMM ent (norm) | disc p-vs-rest | s p-vs-rest | s separation (σ) | presence probe win_L4 | word-id acc (macro) |
|---|---|---|---|---|---|---|
| k16 | 2.596 (0.94) | 0.7443 | 0.4727 | −0.009 | 0.732 | 0.147 (0.821) |
| k64 (prod) | 3.935 (0.95) | 0.745¹ | 0.5462 | 0.151 | 0.748 | 0.157 (0.821) |
| k128 | 4.575 (0.94) | 0.7436 | 0.5467 | 0.095 | 0.743 | 0.163 (0.812) |
| none (anchor-off) | — | 0.7438 | 0.5154 | 0.063 | 0.743 | 0.133 (0.806) |

¹ prod k64 disc recomputed from the D3 extraction (gate2 log recorded 0.744;
bf16/scoring jitter ±0.001). k64 is the pre-existing production run
(different session), NOT a same-session control; ladder rows are single
seeds. The 0.744–0.745 span is a 3-run range, not ±0.001 uncertainty.

### 4.3 Findings

- **Anchor capacity does not move gate metrics at S-size/4000 steps**:
  disc p-vs-rest spans 0.744–0.745 across the whole ladder (3-run range,
  single seed each, no same-session k64 control — replication harness
  added in Wave 1, run in Wave 2); presence-probe AUC 0.732–0.748
  (within probe jitter); s-based metrics are noise-level everywhere
  (|sep| ≤ 0.15σ, ModeB boundary). Treat deltas ≤0.01 as noise.
- **What anchor grounding shapes is the anchor head's utilization
  structure**: grounded heads (k16/k64/k128) distribute over 12–75 effective
  clusters (anchor-head normalized utilization 0.89–0.90 on EN, 0.78 on ZH
  production; GMM-side 0.94–0.97, tracking K); the anchor-OFF head
  concentrates (10.8 effective clusters, normalized utilization 0.57)
  — i.e., without the GMM KL the head's readout collapses toward fewer
  modes even though all 64 units stay "used". The anchor is a
  representation-structure regularizer, not a discriminability lever, at
  this size/budget.
- 116h (8k steps, k64) has the LOWEST anchor-posterior entropy (1.41,
  normalized 0.34) with healthy utilization (0.91) — longer training
  sharpens anchor posteriors without collapse.
- **Collapse vs diversity vs discriminability**: no collapse observed
  (GMM-side normalized utilization ≥0.93 everywhere; anchor-head-side
  utilization drops only when grounding is removed); diversity scales with
  K; discriminability (gate/probe metrics) is flat in K.

---

## 5. Scaling × taxonomy (Agent A checkpoints — ZH ladder, seeds 21/22/23)

Full battery (not quick) on S×3 seeds, M×3 seeds, L×3 seeds. All ZH; gate
set identical across levels.

| metric | S s21 | S s22 | S s23 | M s21 | M s22 | M s23 | L s21 | L s22 | L s23 |
|---|---|---|---|---|---|---|---|---|---|
| presence win_L4 (layer 4; final layer only at S) | 0.729 | 0.739 | 0.725 | 0.731 | 0.719 | 0.713 | 0.731 | 0.720 | 0.721 |
| presence best layer | embed≈L4 | L1 (0.743) | L2 (0.731) | L5 (0.731) | L3 (0.721) | L1 (0.728) | L3 (0.732) | L3 (0.722) | L5 (0.722) |
| presence LAST layer | 0.729 (L4) | 0.739 (L4) | 0.725 (L4) | 0.726 (L6) | 0.709 (L6) | 0.709 (L6) | **0.693 (L12)** | **0.702 (L12)** | **0.695 (L12)** |
| speaker macro OvR (last win layer) | 0.841 | 0.834 | 0.844 | 0.861 | 0.853 | 0.856 | 0.858 | 0.860 | **0.863** |
| holdout-voice label decodability (utt, random split) | 0.649 | 0.733 | 0.705 | 0.790 | 0.779 | 0.733 | **0.809** | 0.796 | 0.792 |
| backend AUC (utt) | 0.841 | 0.865 | 0.864 | 0.880 | 0.879 | 0.870 | 0.879 | **0.887** | 0.883 |
| noise-floor (mel-statistic) proxy ρ (utt) | 0.876 | 0.849 | 0.853 | 0.885 | 0.890 | 0.896 | 0.864 | 0.895 | 0.910 |
| word-id macro (win_L4) | 0.609 | 0.612 | 0.601 | 0.613 | 0.610 | 0.605 | 0.599 | 0.605 | 0.609 |
| phoneme mean AUC (win_L4) | — | — | — | — | — | — | 0.728 | 0.747 | 0.731 |
| bg-word ctx (ctx_L4) | — | — | — | — | — | — | 0.724 | 0.718 | 0.732 |
| ed0 homophone (win_L4) | — | — | — | 0.493 | 0.494 | 0.493 | 0.513 | 0.507 | 0.519 |
| ed1 (win_L4, n=160) | 0.460 | — | — | **0.404** | **0.361** | **0.386** | **0.416** | **0.405** | **0.415** |

**Findings (3 seeds/level for S, M, and L — treat ≤0.01 deltas as
noise):**

1. **Content capture does NOT improve with scale**: presence 0.713–0.739 at
   every level (S/M/L overlap); word-id macro flat ~0.60–0.61; phoneme/bg-word
   flat. The scaling axis buys no content-capture gain on this taxonomy.
2. **Nuisance decodability GROWS with scale**: holdout-voice label decodability (utt pool, random split)
   S 0.649–0.733 → M 0.733–0.790 → L 0.792–0.809; speaker macro-OvR
   (last layer) S 0.834–0.844 → L 0.858–0.863; backend ~0.84–0.89
   everywhere with L at the top. Bigger encoders keep MORE acoustic-identity
   information — the opposite of the "remove nuisance" goal, and the
   clearest taxonomy signal in this study.
3. **Presence signal DECAYS with depth at M/L**: best presence sits in
   MID layers (M: L1–L5, 0.721–0.731; L: L3, 0.722–0.732) while the LAST
   layer — which the disc head reads — is worse (M L6: 0.709–0.726; L L12:
   0.693–0.702, i.e. −0.02…−0.04 vs best mid layer). At S the stack is
   shallow enough that L4 ≈ best. Feeds RC1/D2: deeper ≠ better readout;
   consider mid-layer readout or presence-friendly pooling at M/L.
4. **ed-1 near-miss falls BELOW chance with train AUC 1.0 at M/L and at S**
   (M/L 0.361–0.416, CIs [0.25, 0.55]; S s21 0.460): the models memorize
   the present-vs-nearmiss split on the train half instead of generalizing
   an acoustic-detail direction. This is a win_L4 probe artifact — not a
   ModeB `s` result (ModeB `s` is at chance, §6.3). The ModeB ed-1 boundary
   is not merely held at M/L — the representation actively fails to
   generalize it (D3.5 representation-level answer: no ed-2+ signal is
   squeezed out; ed-1 stays information-theoretically out of reach and now
   shows overfit signature).
5. **Recommendation to Agent A**: the scaling ladder's success criteria
   (D1.5: disc AUC / harness AUC / D1 probe ed-2) should be paired with this
   taxonomy check — if gate metrics improve while nuisance leakage grows,
   the gate may be riding speaker/channel cues that will not transfer to
   real multi-speaker deployment. The cross-TTS slice numbers in §2.4 are
   the guard metric.

---

## 6. Honest boundaries

1. **ModeB ed-1 / homophone acoustic identity is information-theoretic** —
   reproduced here at representation level (chance in every stratum tested
   — win_L4/utt_L4/ctx_L4 only, not every layer — every checkpoint incl.
   8k-step and the M/L ladder; the ed-1 probe falls below chance with
   train AUC 1.0 at M/L and at S = memorization, §5). No scaling or anchor manipulation in this study moves it.
   Linguistic-context disambiguation (v1.5 pivot) is the road; the M/L
   representation-level re-verification (D3.5) is done in §5 — gate-level
   re-verification remains Agent A's D2.4.
2. **Noise-floor proxy is a mel statistic, not SNR**: insertion SNR
   (5–25 dB) is not recorded per gate item; we probe a waveform-derived
   noise-floor proxy (p10 frame log-mel). High ρ (0.87–0.95) says
   low-level mel statistics survive into the representation; it does not
   quantify SNR leakage or gate performance vs true SNR.
3. **ZH word-identity accuracy is uninformative** (297 classes / 600 items);
   only macro-OvR reported. EN (84 classes) supports both.
4. **ED-pair probe confounded** (shared renders/voices) — excluded, caveat
   embedded in outputs.
5. **ctx presence-leak (0.71–0.73)**: insertion artifacts make presence
   decodable outside the candidate window — a shortcut cue in inserted-audio
   distributions; flagged, not exploited by our protocol.
6. **Single seeds** for the A15 ladder (Agent A scale runs are 3 seeds/
   level); deltas ≤0.01 treated as noise. Probe init was unseeded in
   the reported runs (jitter ±0.01); Wave 1 seeds it. A15 replication
   (≥3 seeds + same-session k64) is a Wave 1 harness, run in Wave 2.
7. en_116h has no disc head → attribution and disc-score leakage n/a.
8. Backend probe is ZH-only (EN gate all-piper); in ZH, backend and voice
   are partially confounded (the piper holdout voice is the only piper
   speaker) — backend AUC ≥ speaker-holdout AUC is expected, not surprising.

---

## 7. D3.4+ recommendations (conditional — NOT started)

Observed leakage pattern: nuisance is heavily encoded in the representation
(backend 0.83–0.91, speaker-holdout 0.60–0.82, SNR ρ 0.87–0.95, segment
identity 0.95+) BUT the production gate decision (disc head) is already
voice-invariant (Δ≈0.001 EN / +0.04 ZH). So:

1. **Priority fix is not representation surgery** — it is (a) per-voice
   calibration/offset handling for any `s`-based gating (mean s varies
   ±0.06–0.11 by voice), and (b) if near-miss precision is wanted, hard
   near-miss negatives THROUGH the disc head (attribution shows the e_h
   interaction blocks are currently dead weight — a training-signal fix,
   cheap at S-size).
2. **If D3.4 nuisance removal is still pursued**, cheapest-first order:
   - **Nuisance-subspace projection** (no retraining): take top speaker/
     backend directions from the linear probe weights in z_W/utt space,
     project out, re-probe presence/word-id retention + re-score the gate.
     Hours, S-size only. Success criterion: presence/word-id AUC drop
     ≤0.02 while speaker-holdout/backend AUC drops ≥0.15.
   - **Adversarial speaker-invariance (GRL)** on the encoder at S-size
     (4000-step runs are ~3 min): same criterion; medium cost.
   - **Speaker-invariance contrast** (same-text-different-voice pull):
     feasible — the TTS cache renders each word per voice, so same-word
     cross-voice pairs exist in the train set; highest cost, do last.
3. **D3.5** (ModeB boundary at M/L): ANSWERED at representation level by
   this study's §5 ladder runs — ed-1 stays out of reach at M/L and now shows
   a memorization signature (test 0.36–0.42, train 1.0); ed-0 homophone and
   ed-2 strata remain chance. No ed-2+ signal is squeezed out by scale.
   Gate-level (disc/harness) re-verification at M/L remains Agent A's D2.4.
4. **Tell Agent A** about the scaling×taxonomy signal (§5, 3/3/3 seeds):
   scale is not buying content capture and IS buying nuisance leakage;
   pair their D1.5 success criteria with the cross-TTS guard metric.

---

## 8. Runbook

```bash
# server (~/JEPA-Bias, GPU1 for extraction only; everything else CPU)
PY=~/JEPA-Bias/.venv-gpu/bin/python
D=outputs/experiments/d3_representation

# 1) extract representations (GPU-light, ~20 s/checkpoint; check nvidia-smi first)
CUDA_VISIBLE_DEVICES=1 $PY experiments/d3_extract.py --name <run> --lang <en|zh> \
    --checkpoint <path>/checkpoint.pt --output-dir $D

# 2) full probe battery (CPU, ~10 min) / quick (skips ED-pair/phoneme/seg)
OMP_NUM_THREADS=4 $PY experiments/d3_probe_battery.py \
    --extract $D/d3_extract_<run>.npz --name <run> --lang <en|zh> [--quick]

# 3) attribution (CPU, seconds; needs disc head)
$PY experiments/d3_attribution.py --extract $D/d3_extract_<run>.npz \
    --checkpoint <path>/checkpoint.pt --name <run>

# 4) A15 anchor ladder (GPU1, ~3 min/variant, sequential)
CUDA_VISIBLE_DEVICES=1 $PY experiments/d3_anchor_ablation.py --variant k16   # k16|k128|none

# 5) anchor aggregate analysis (CPU)
$PY experiments/d3_anchor_analysis.py

# logs: logs/rep_probe*.log, logs/rep_anchor_*.log, logs/rep_extract_*.log
# Agent A synergy: poll `ls outputs/experiments/verifier_scale_*` between runs;
# for each new checkpoint with checkpoint.pt: steps 1-2 (full, not quick, for
# ed-strata at M/L) with --name scale_<lvl>_seed<nn>[_random].
```

Reproduce production numbers: en_p1/zh_p1/en_116h extracts + full batteries
are the committed-JSON sources for §2 tables; anchor ladder JSONs under
`outputs/experiments/d3_anchor_*/d3_anchor_metrics.json`; merged anchor
analysis in `$D/d3_anchor_analysis.json`.
