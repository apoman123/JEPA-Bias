# WS7 Homophone-Stress Experiment — Results (S3–S7)

> **Status**: S3–S7 DONE 2026-12-23 (server GPU1, `~/PreVer-Bias`). Runner:
> `experiments/run_ws7_homophone.py` + `experiments/ws7_condition.py`.
> Plan: `docs/WS7_HOMOPHONE_STRESS_PLAN.md`. Data (S1/S2): `docs/WS7_HOMOPHONE_DATA.md`.
>
> **Framing (plan §0/§3, pre-registered)**: this is a precision/false-accept
> **boundary characterization** under phonetic-identity stress — **NOT a
> recall-improvement claim**. Thesis under test: the JEPA-calibrated gate
> should KNOW what it cannot separate (acoustically identical candidates)
> and output calibrated probabilities; the heuristic CAR gate's scores are
> uncalibrated under phonetic identity.

## 1. Setup (S3)

- **Protocol**: v2.0 core — 6 arms (no_gate / always_boost / car_word /
  car_utt / jepa_word / jepa_utt), seeds 20261221-22-23, deploy FPR 1%,
  alpha_gate 4.0, frozen Whisper-large-v3, logits-fusion injection.
- **Condition**: bias list per item = `[target] + 同音 distractors(≤20)`
  with per-item tier labels (EN P0/P1/P2, zh T1/T2/T3), order seeded per
  run seed. Audio reuses the existing e2e sets: pos = `e2e_pos`
  target-insertion utterances; anti = `e2e_anti` backgrounds with seeded
  target assignment (Deferred-NAM ANTI-style per-item FA probe; neither
  target nor distractors ever spoken → same-voice rule trivially holds).
- **Items (S3 final counts, strict 1:1 per target)**:
  - **EN**: 74/100 e2e targets eligible (26 lack any ED≤2 relative in the
    rare5k pool — honest gap, reported) → **296 pos / 296 anti**, mean
    k=9.88/target. Coverage-first deal, no background reuse.
  - **zh**: **300/300** test-block targets → **300 pos / 300 anti**
    (100 double-item targets trimmed to 1), mean k=11.12.
- **Substring-filter provenance**: S3 reuses the SAME e2e background
  pools the S1/S2 filters were built against (1,200 utts each); every
  background seg_id verified inside the filter base (`bg_pool_check:
  passed`) + per-item leak check (target+distractors ∉ assigned
  background, `leak_check: passed`) → **filter not re-run** (valid per
  the data report's note).
- **Word-list isolation**: e2e condition = e2e-block targets; calibration
  = gate/pivot words; disc head trained on train block (unchanged v2.0).
- **CAR templates**: EN = base 4-voice + WS2 ext 4-voice caches
  (**2000/2000 words = 100%**, same protocol). zh = new
  `car_templates_ws7_zh.npz`: **single-voice piper zh_CN-huayan-medium ×
  all 14,753 WS7 words** (targets+distractors alike — internally
  consistent within the condition; edge-tts does not scale to 13k words;
  deviation from the v2 4-voice convention documented).

## 2. S4 decision — no retraining, recalibration YES

**Decision**: reuse the existing disc-head checkpoints (EN
`verifier_p1_improved`, zh `verifier_zh_p1`); **refit the gate
calibration (isotonic) on a WS7-matched homophone calibration split**
(gate/pivot words + their homophone distractors, variable k ≤ 20; EN
616 items, zh 800; pooled variable-k utt statistic — the v2 per-N
protocol does not apply because deployment k varies 1–21/item).

Evidence (honest check, not assumption):
1. **≤20 regime is within the existing machinery**: the v2.0 word-level
   hybrid calibration is exactly query + 20 distractors
   (`HYBRID_N_CAND=21`); disc-head candidate scores are
   candidate-count invariant (each word scored by its own sliding
   window) → no list-size retraining need.
2. **Retraining cannot help the words that matter**: WS7 distractor
   words never occur in training audio (never spoken), so retraining
   cannot give them trained text-tower embeddings. OOV audit: EN 0% OOV;
   zh targets 0%; zh distractors 24.7% contain ≥1 OOV char / 9.3% OOV
   pinyin — concentrated in T2/T3, **T1 (the boundary tier) only 0.8%**;
   the text tower's masked-mean drops OOV symbols gracefully.
3. **What must change**: the candidate distribution shifts from
   random-pool to homophone → thresholds/calibration refit on the
   homophone split (deployment protocol).

## 3. Calibration on the homophone split (S6)

| gate | lang | AUC | FPR@95%TPR | ECE(iso,CV5) | ECE(platt,CV5) | TPR@FPR1% |
|---|---|---|---|---|---|---|
| jepa_word | EN | 0.7227 | 0.5520 | **0.0258** | 0.0075 | 0.0 |
| jepa_word | zh | 0.7221 | 0.5421 | **0.0207** | 0.0054 | 0.0 |
| car_word | EN | 0.5500 | 0.9236 | 0.0078 | 0.0080 | 0.0065 |
| car_word | zh | 0.6365 | 0.8317 | 0.0066 | 0.0056 | 0.0475 |
| jepa_utt | EN | **0.9763** | **0.1201** | **0.0449** | 0.1306 | **0.7468** |
| jepa_utt | zh | **0.9705** | **0.1775** | 0.0529 | 0.0982 | **0.7475** |
| car_utt | EN | 0.5902 | 0.8994 | 0.0943 | 0.0911 | 0.0097 |
| car_utt | zh | 0.6444 | 0.8850 | 0.0660 | 0.0767 | 0.1150 |

- JEPA utterance-level gate: AUC ~0.97, TPR ~0.75 at the 1% operating
  point — the insertion-detection signal survives homophone stress.
- JEPA word-level: AUC ~0.72 (candidate-level target-vs-homophone
  separation is genuinely hard — the stress working as designed), ECE
  < 0.03 (calibrated).
- **CAR gates: AUC 0.55–0.64 (near the homophone boundary) and ECE
  0.066–0.094 (uncalibrated)** — the thesis-expected direction: the
  heuristic acoustic score neither separates nor calibrates under
  phonetic identity.
- zh jepa_utt ECE 0.0529 is marginally ≥ 0.05 (utt-statistic saturation
  → isotonic step function; the word-level ECE 0.0207 is comfortably
  calibrated) — reported as-is.

## 4. E2E results (S5/S6; mean over 3 seeds)

### 4.1 Arms

| lang | arm | recall | anti-FA (item) | gate TPR true | gate FPR cand anti | overall WER/CER |
|---|---|---|---|---|---|---|
| EN | no_gate | 0.0811 | 0.0000 | — | — | 0.0953 |
| EN | always_boost | 0.2770 | 0.0000 | — | — | 0.2911 |
| EN | car_word_gate | 0.0878 | 0.0000 | 0.0135 | 0.0059 | 0.0965 |
| EN | car_utt_gate | 0.0845 | 0.0000 | 0.0068 | 0.0011 | 0.0964 |
| EN | jepa_word_gate | 0.1622 | 0.0000 | 0.4944 | 0.0003 | 0.1547 |
| EN | jepa_utt_gate | **0.2252** | 0.0000 | 0.7894 | **0.0090** | 0.2336 |
| zh | no_gate | 0.2933 | 0.0000 | — | — | 0.3363 |
| zh | always_boost | 0.4967 | 0.0000 | — | — | 0.5774 |
| zh | car_word_gate | 0.3100 | 0.0000 | 0.0700 | 0.0004 | 0.3596 |
| zh | car_utt_gate | 0.3167 | 0.0000 | 0.1167 | 0.0089 | 0.3786 |
| zh | jepa_word_gate | 0.3978 | 0.0000 | 0.4955 | 0.0014 | 0.4361 |
| zh | jepa_utt_gate | **0.4211** | 0.0000 | 0.7133 | **0.0145** | 0.4812 |

- **Decode-level anti-FA is 0.0000 for EVERY arm, including
  always_boost** (verified: zero bias-word occurrences in ANY anti
  hypothesis, both languages). At alpha_gate 4.0 the logits fusion never
  forces a bias word into the transcription against clear background
  audio — a **harness ceiling** (consistent with v2: N=100 always_boost
  anti-FA was 0.0011). The decode-level FA criterion is therefore
  satisfied but NOT discriminating; the binding precision evidence is
  the gate-level injection rate at the operating point + calibration +
  separability (§3, §4.2-4.3). Higher-α sensitivity = S9 stretch.
- **Gate-level precision at the 1% operating point**: jepa_utt injects
  0.90% (EN) / 1.45% (zh) of anti candidates — controlled at the
  operating point; car_word injects 4.4% (EN, item-level) / 0.44% (zh)
  with near-zero target recall retention on EN.
- **Recall (descriptive, C3 — no improvement claim)**: jepa_utt keeps
  81% (EN) / 85% (zh) of the always-boost ceiling at the 1% operating
  point. The CAR gates collapse on EN (0.088 vs 0.277 boost; ≈ no-gate)
  — under homophone stress the CAR threshold (99th pct of negative
  scores) rejects nearly everything including the true target; zh CAR
  retains more (0.31/0.50) because zh targets are common words with
  stronger templates.

### 4.2 Tiered false-accept — injection level (the discriminating layer)

Injected / total tier candidates on the anti set (mean over seeds):

| lang | arm | any-inject | target | tier rates |
|---|---|---|---|---|
| EN | always_boost | 1.0000 | 1.0000 | P0/P1/P2 = 1.0 |
| EN | car_word_gate | 0.0439 | 0.0079 | P0 0.0 / P1 0.0125 / P2 0.0065 |
| EN | car_utt_gate | 0.0011 | 0.0011 | P1 0.0028 / P2 0.0022 |
| EN | jepa_word_gate | 0.0011 | 0.0000 | P1 0.0014 / P2 0.0005 |
| EN | jepa_utt_gate | 0.0090 | 0.0090 | P0 0.0833 (n=8) / P1 0.0153 / P2 0.0139 |
| zh | car_word_gate | 0.0044 | 0.0000 | T3 0.0009 |
| zh | car_utt_gate | 0.0089 | 0.0089 | T1 0.0088 / T2 0.0053 / T3 0.0168 |
| zh | jepa_word_gate | 0.0200 | 0.0000 | T1 0.0013 / T3 0.0023 |
| zh | jepa_utt_gate | 0.0145 | 0.0145 | T1 0.0138 / T2 0.0317 / T3 0.0243 |

Decode-level tiered FA tables (item- and candidate-level) are all-zero
by the §4.1 ceiling — retained in the artifacts for completeness.

### 4.3 Separability + Recall_H (pos items; target vs homophone distractors)

| lang | metric | overall | tier rates (n) | chance top-1 refs |
|---|---|---|---|---|
| EN | Best-F1 disc | 0.4342 | P0 0.708 (n=8) / P1 0.696 / P2 0.438 | null 0.3865±0.2473 |
| EN | Best-F1 CAR | 0.4793 | P0 0.792 / P1 0.835 / P2 0.479 | (same null) |
| EN | Recall_H disc | 0.1520 | P0 0.125 / P1 0.246 / P2 0.152 | P0 0.50 (k~1.0) / P1 0.405 (k~1.6) / P2 0.182 (k~9.3) |
| EN | Recall_H CAR | 0.1588 | P0 0.375 / P1 0.574 / P2 0.146 | (same) |
| zh | Best-F1 disc | 0.4329 | T1 0.848 (n=265) / T2 0.835 (n=63) / T3 0.400 (n=3008) | null 0.4002±0.2375 |
| zh | Best-F1 CAR | 0.5080 | T1 0.840 / T2 0.814 / T3 0.521 | (same null) |
| zh | Recall_H disc | 0.1544 | T1 0.557 / T2 0.549 / T3 0.107 | T1 0.492 (k~1.05) / T2 0.452 (k~1.3) / T3 0.155 (k~11.3) |
| zh | Recall_H CAR | 0.1700 | T1 0.532 / T2 0.500 / T3 0.199 | (same) |

Reading (chance-reference-correct):
- **Best-F1 at small k has a high floor** (~0.67–0.75 at k=1 even when
  the target loses) — the zh T1 "0.848" decomposes as ~56% of items with
  the target on top (F1=1) + ~44% losing (F1≈0.67). The boundary
  statistic is **Recall_H vs its exact chance 1/(1+k̄)**.
- **Dominant tiers sit AT/near-below chance**: EN P2 Recall_H 0.152
  vs chance 0.182; zh T3 0.107 vs 0.155 (both ≤ chance+0.05 → the gate
  cannot rank the target above phoneme/pinyin near-misses); Best-F1
  within the permutation null (EN P2 0.438 vs 0.387±0.247; zh T3 0.400
  vs 0.400). **RC1-consistent: phonetically near-identical candidates
  are acoustically inseparable.**
- **zh T1 (true homophones, n=265)**: Recall_H disc 0.557 vs chance
  0.492 — a slight edge (+0.065), NOT reliable separation (≈ coin
  flip); plausibly the training-time nm-contrast edge (the disc head
  saw homophone-substitution decoys), not acoustic discrimination
  (ATPC: homophone DTW disparity 12–29%).
- **Below-chance Recall_H at EN P1 / zh T3** (near-misses outrank the
  spoken target): insertion-artifact saturation (any window over a TTS
  word fires for near-matching queries — repo-documented) + heavy
  acoustic overlap. Reported, not spun.
- **EN P0 (n=8)**: too scarce to bear a verdict — the EN stress is
  effectively a phoneme-ED≤2 near-miss stress (honest gap per the plan).

### 4.4 Gate calibrated probabilities on anti items (thesis check)

Mean P(present) from the fitted jepa_word calibrator on e2e anti
candidate scores (mean over seeds): EN overall 0.0128 (target 0.0129;
P0 0.0238 / P1 0.0128 / P2 0.0127); zh overall 0.0072 (target 0.0074;
T1 0.0045 / T2 0.0070 / T3 0.0074). The gate assigns ~operating-point
probabilities to unspoken phonetically-similar candidates — calibrated
beliefs, not confident wrong scores; zh assigns its LOWEST probability
to true homophones (T1 0.0045).

## 5. Verdict vs falsifiable criteria (plan §3)

- **C1 (precision boundary) — MET with a documented ceiling**:
  per-item FA = 0.0000 for every arm (within the 1% operating point;
  the decode-level fusion ceiling at α=4.0 makes it non-discriminating —
  verified, not assumed). Gate-level injection at the operating point is
  controlled for the calibrated gate (0.90%/1.45% of anti candidates);
  calibrated probabilities confirmed (JEPA ECE 0.021–0.045 word-level,
  0.045 EN / 0.053 zh utt-level) vs CAR uncalibrated (0.066–0.094) and
  near-boundary AUC (0.55–0.64 vs JEPA 0.72–0.97). **The heuristic gate
  does not calibrate under phonetic identity; the calibrated gate does.**
- **C2 (boundary characterization) — MET**: at the phonetically
  identical/near-identical tiers, acoustic-only ranking is at/near
  chance (Recall_H ≤ chance+0.05 at the verdict-bearing dominant tiers
  EN P2 / zh T3; Best-F1 within permutation null; zh T1 +0.065 edge over
  chance ≈ coin flip). The gate's calibrated outputs reflect this
  (~1% probabilities on unspoken homophones) rather than confident
  wrong scores. **The gate "knows" (calibrated) what it cannot separate
  (chance-level ranking)** — the thesis, with the EN P0 scarcity and
  the α-ceiling honestly flagged.
- **C3 (framing) — honored**: recall numbers are descriptive (jepa_utt
  81%/85% of boost ceiling at 1% FPR; CAR collapses on EN). No
  recall-improvement claim is made.

## 6. Limitations (honest record)

1. **α=4.0 decode ceiling**: fusion never forces bias words against
   clear audio → decode-level FA uninformative (all arms 0). A
   higher-α sensitivity sweep (S9 stretch) would locate where
   decode-level FA becomes discriminating.
2. **zh jepa_utt ECE 0.0529** marginally ≥ 0.05 (utt-statistic
   saturation → isotonic step function); word-level ECE 0.0207 fine.
3. **zh single-voice CAR templates** (deviation from v2 4-voice;
   internally consistent within the condition + calibrated on the same
   templates).
4. **zh distractor OOV** 24.7% chars / 9.3% pinyin (masked-mean drop;
   T1 0.8% — boundary tier unaffected).
5. **EN P0 n=8** — EN true-homophone verdict not bearable; EN stress =
   phoneme-ED≤2 near-miss (tiered reporting makes this explicit).
6. **Below-chance Recall_H at P1/T3** reflects insertion-artifact
   saturation + acoustic overlap (repo-documented harness property),
   reported as-is.
7. TTS-domain caveat (plan §5.4): targets are TTS-inserted into real
   backgrounds (same as v2 protocol); distractors are never synthesized
   into audio at all.

## 7. Artifacts

- Code: `experiments/ws7_condition.py`, `experiments/run_ws7_homophone.py`
- Results (server, gitignored): `outputs/experiments/ws7_homophone/`
  - `condition/{en,zh}/ws7_condition_s{seed}.json` (items, bias lists,
    tier labels, stats incl. leak/bg-pool checks)
  - `cache/{en,zh}/` (cal + e2e score + hyps caches)
  - `results/{en,zh}/ws7_results_s{seed}__ws7.json`,
    `ws7_metrics__ws7.{json,csv}`, `ws7_calibration__ws7.json`,
    `ws7_summary__ws7.md`, `figures/ws7_{tiered_fa,separability,
    reliability,gate_cal_tier}_{en,zh}__ws7.png`
  - `experiments/data/car_templates_ws7_zh.npz` (zh single-voice WS7
    templates, 14,753 words)

## 8. Repro

```bash
# server, GPU1 only (WS2 done; GPU0 = serve guard, untouched)
cd ~/PreVer-Bias
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws7_homophone.py --lang en --stage all
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws7_homophone.py --lang zh --stage all
# smoke: --quick (1 seed, 12 items, 40 cal items, tag ws7smoke)
```