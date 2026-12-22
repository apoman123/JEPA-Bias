# Context Disambiguation Experiment Plan (real linguistic/semantic context features)

> **Created**: 2026-12-22. Companion to `docs/PIVOT_EXPERIMENT_PLAN.md` (pivot: Mode A
> acoustic gate + LM/context disambiguation). This document upgrades the pivot's
> "LM/context disambiguation" from a phoneme-edit-distance heuristic to REAL
> pretrained-LM context features, defines the near-miss disambiguation task, and
> pre-registers the full experiment matrix + success criteria.
> **Honesty clause**: if context features do not help, the negative is reported
> plainly with numbers. No fabrication, no post-hoc story-shaping (predictions
> below are pre-registered).

---

## 0. The claim-vs-implementation gap (motivation, verified in code)

The pivot headline claim is 「声学模糊、语言消歧」(acoustic ambiguity, linguistic
disambiguation). But in `experiments/pivot_protocol.py`, the "LM/context" stage
(`phonesim` + `first_pass_confirmation`) computes **phoneme edit-distance
similarity** (CMU dict g2p) between a candidate bias word and first-pass
hypothesis tokens. That is a PHONETIC matcher, not a language model:

1. It uses no surrounding WORDS/semantics — only phoneme strings.
2. It fails the near-miss task by construction: near-miss w vs w′ are phonetically
   similar BY DEFINITION (RC1: acoustic/phonetic equivalence is the whole problem),
   so phoneme edit distance cannot rank them.
3. Empirically the hybrids collapsed: b4_gate_lm recall 0.128, b5_utt_lm 0.130 vs
   gate-only b3u 0.309 (3-seed, `pivot_results__s3.json`). Mechanism (verified from
   caches): the noisy first-pass hypothesis passes only ~14% of true words at
   phonesim ≥ 0.7, and θ was tuned to 0.8 → the true candidate is filtered out.

**Pilot measurements (2026-12-22, server GPU1, 150 e2e_pos items × 20 distractors,
cached first-pass hyps tag s3):**

| signal | AUC (true word vs distractors) | P(true ∈ top-10) | P(true ∈ top-20) |
|---|---|---|---|
| lexical exact match in hyp | 0.570 | (binary; 11.7% of hyps contain true word) | — |
| phonesim max (existing heuristic) | **0.636** | 0.647 | **0.987** |
| DistilBERT cloze, all positions | 0.535 | 0.540 | 0.967 |
| DistilBERT cloze, insertion ±2 / ±5 | 0.527 / 0.528 | — | — |

Text-only semantic probe (16 hand-built contrastive sentences, masked-LM picks the
contextually-correct member of a near-miss pair): **12/16 = 0.75**.

**Reading (drives the whole design):**
- In the insertion protocol the background is domain-random literature text: it
  carries NO semantic information about the inserted hotword, so a real LM context
  score is at chance for *candidate selection* (AUC 0.53). The only usable
  utterance-internal signal is the phonetic/lexical TRACE of the inserted word in
  the noisy first-pass hypothesis (phonesim AUC 0.64).
- The real LM DOES disambiguate when the context is semantically informative
  (probe 0.75) — i.e., the 「语言消歧」 claim is true in the regime where language
  carries information, and false (by protocol construction) in random-background
  insertion. Both regimes are measured and reported; neither is hidden.
- The actionable win hypothesis for E2E is not "LM picks the true word" but
  **filtered injection**: b3u injects all ~100 candidates on detection (recall
  0.309 but u_wer 0.730 — boosted words corrupt the transcript). P(true ∈
  top-20 phonesim) = 0.987 → a context-score top-k injection can keep most of the
  recall at far lower background damage. This is tested head-to-head.

## 1. Design decisions (choices + why)

### 1.1 LM choice: frozen DistilBERT-base-uncased (66M) cloze scorer — option (a)

- `transformers` is already a dependency; DistilBERT downloads once (server has
  HF access; model cached in `~/.cache/huggingface`).
- 66M frozen params — inside the lightweight-addition budget (the trainable
  verifier is untouched; the scorer is inference-only).
- Masked LM = the natural tool for "does this word fit THIS context" (cloze /
  pseudo-log-likelihood), using only surrounding WORDS.
- **Why not (b) Whisper's decoder LM**: scoring candidates through Whisper couples
  the linguistic score to the acoustic encoder and re-decoding (expensive, and not
  a clean text-only context signal).
- **Why not (c) a trained contextual scorer**: the pilot shows no learnable
  context→hotword signal exists in random-background insertion (nothing to learn
  beyond word priors), and training would add a component + data-isolation risks
  for a signal that cannot exist in this protocol.
- LM-type ablation covers: cloze-LM / phonesim-trace / lexical-trace / fused /
  random (negative control).

### 1.2 Context features (`src/prever_bias/models/context_scorer.py`)

1. **Linguistic context window**: the first-pass transcript is the utterance's
   linguistic context. Words around the candidate insertion point ±K (K ∈ {all,
   2, 5}; insertion point mapped proportionally from `pos_span_s`, the same
   mapping as the corrected reference — used for the WINDOW ablation only; the
   default scorer is position-agnostic max-over-positions).
2. **LM contextual appropriateness**: `ClozeContextScorer` — pseudo-log-likelihood:
   substitute the candidate's subwords at each context position, mask each
   subword in turn, score = mean log P(subword | surrounding words); aggregate =
   max over positions. Real pretrained LM, words-only.
3. **Trace scorers**: lexical exact match; phonesim (existing heuristic, wrapped
   via injected callable so `src/` stays independent of `experiments/`).
4. **Fusion**: z-normalize each component with calibration-split statistics
   (gate-block words — disjoint from e2e words), weighted sum with weight λ
   (ablation: LM-only / trace-only / fused 0.5-0.5).

### 1.3 Decision rules (fusion with the acoustic gate — ablated)

The acoustic utt-gate (Mode A, calibrated, AUC 0.9877) is kept AS-IS: it proposes
("was an insertion detected?"). Word-level rules decide what to inject when it fires:

- `topk`: inject the top-k candidates by context score (k ∈ {5, 10, 20}).
- `thresh`: inject candidates with score ≥ θ; θ calibrated on `pivot_cal`
  (gate words) to candidate-level FPR ≤ 5% (raw-score discipline, same as pivot).
- `inject-all` (= b3u behavior) is the gate-only reference.

### 1.4 Methods (one harness, identical protocol: b_tokens>0 corrected refs,
same bias-list builder, same alpha_gate=4.0, same tau_utt @ 1% FPR, same seeds)

| method | gate | word selection | role |
|---|---|---|---|
| b0_no_bias … b5_utt_lm | — | — | REUSED from `pivot_results__s3.json` (identical protocol; not re-run) |
| **b6_ctx_topk** | utt | top-10 fused (LM+phonesim) | context-enhanced headline |
| **b7_ctx_thresh** | utt | score ≥ θ_ctx (calibrated) | context-enhanced, precision-controlled — **(a) independent scoring** |
| **b8_pstopk** | utt | top-10 phonesim only | ablation: LM off (trace-only) |
| **b9_lmtopk** | utt | top-10 LM cloze only | ablation: LM-only (expected ≈ chance per pilot) |
| **b10_randtopk** | utt | top-10 seeded random | negative control |
| **b11_ctx_compare** | utt | clear accepts (disc ≥ τ_hi) + **band winner-take-all by linguistic fit** (τ_lo ≤ disc < τ_hi; argmax fused ctx score) | **(b) comparison-based disambiguation** |
| **b12_ctx_cmpnm** | utt | inject w iff ctx(w) ≥ ctx(twin(w)) (phonological near-miss twin; seeded coin on ties) | **(b) counterfactual comparison** — Mode B's structure in the linguistic domain |
| **b13_ctx_both** | utt | inject w iff ctx(w) ≥ θ AND ctx(w) ≥ ctx(twin(w)) | **(c) both** (independent + counterfactual) |

### 1.5 Comparison-based disambiguation (user directive 2026-12-22)

Mode B's (failed) core idea was the **counterfactual comparison**: compare
hypotheses w vs w′ rather than absolute scores. That idea is sound — it was
applied in the WRONG domain (acoustic residuals, where RC1 kills it because
w/w′ are acoustically equivalent). It is re-applied here in the **LINGUISTIC
domain**: when the acoustic gate is uncertain (borderline band / per-candidate
counterfactual), candidates are compared by their linguistic fit in context
(relative: which candidate yields higher P(candidate|context)) and the winner
is picked. Ablation families (reported explicitly in the results tables):

- **(a) independent scoring only** — b7_ctx_thresh (absolute θ on fused ctx).
- **(b) comparison / counterfactual** — b11_ctx_compare (band winner-take-all)
  and b12_ctx_cmpnm (ctx(w) vs ctx(twin(w)); the direct w-vs-w′ linguistic
  counterfactual, s = ctx(w′) − ctx(w) in Mode B's form).
- **(c) both** — b13_ctx_both (independent threshold ∧ twin counterfactual).

NM analogues (nm_b11_compare / nm_b12_cmpnm / nm_b13_both) run on NM-A1/A2,
plus a score-only **pairwise counterfactual metric**: accuracy of the
linguistic comparison picking the SPOKEN w′ over the unspoken query w
(chance = 0.5). Twin maps use the RAW near-miss (no in-list fix-up) so
twin(w) stays the phonological near-miss even when it is itself a list member
(the A2 w-vs-w′ case).

## 2. Experiments

### 2.1 E2E biasing (fixed protocol, `outputs/experiments/context_e2e/`)

- Seeds {20261221, 20261222, 20261223}; N ∈ {0, 100}; gate_fpr 0.01; alpha_gate 4.0.
- Metrics: hotword_recall, hotword_f1, b_wer, u_wer, pos_background_wer,
  anti_false_accept, overall_wer (+ gate internals: injected-true-word rate,
  injected-distractor rate).
- Headline table: method × metric, 3-seed mean ± std; paired item-level bootstrap
  CIs for the context-vs-gate-only contrasts (reuse `analyze_pivot` discipline).

### 2.2 Near-miss disambiguation task (NEW)

**NM-A (in-protocol, w′-inserted audio)** — ~240 items, e2e-block words w with
their nm w′ (filtered to real-word pairs where needed), backgrounds utterance-
disjoint from e2e_pos/e2e_anti/pivot_cal, same insertion pipeline (SNR 5–25 dB,
speed 0.9–1.1, RIR 0.3, 20% cross-TTS). The audio contains w′; the query hotword
is w. Two conditions:
- **NM-A1** bias list `[w] + distractors` (w′ NOT in list): does the system leak
  the unspoken query w into the output? Metrics: nm_false_accept (w in hyp),
  w′-recall, b_wer vs the spoken-word reference, u_wer.
- **NM-A2** bias list `[w, w′] + distractors`: disambiguation accuracy =
  injection set contains w′ and not w; plus E2E w′-recall / leakage.
- Methods: b0, gate+inject-all (gate-only analog of b3u), b6/b7-style context
  selection, b8-style phonesim top-k.
- Expected honest outcome (pre-registered): the acoustic gate FIRES on w′ audio
  (RC1 equivalence; calibration nearmiss_diag mean disc 0.9687 confirms), so
  gate-only cannot suppress w-leakage; context filtering can only reduce it
  marginally (the trace matches w′, but w is phonetically close to the trace too).

**NM-B (semantically-informative controlled probe)** — the regime where
「语言消歧」 is actually testable: template sentences with a slot filled by one
member of a filtered (w, w′) pair (both real words), TTS-synthesized as full
sentences (piper, same voices); balanced design (half speak w, half speak w′).
Measures:
- (i) text-level ranking accuracy: which member does each scorer rank first given
  the first-pass transcript? (LM cloze vs phonesim vs lexical vs random) — the
  direct test of "language resolves what acoustics cannot".
- (ii) E2E injection accuracy with bias list {w, w′} + distractors per method.
- Clearly labeled as a controlled synthetic probe (template contexts, clean TTS
  audio); NOT mixed into protocol tables.

### 2.3 Ablations

| ablation | variants |
|---|---|
| context on/off | b3u (inject-all) vs b6/b7 (context-filtered) |
| LM type | cloze-LM / phonesim / lexical / fused / random control |
| fusion method | topk(k) / thresh(θ) / inject-all |
| k (selection size) | 5 / 10 / 20 |
| context window K | all positions / ±2 / ±5 around insertion |
| λ fusion weight | LM-only / 0.5-0.5 / trace-only |
| **decision structure** | **(a) independent (b7) / (b) comparison (b11, b12) / (c) both (b13)** — §1.5 |

### 2.4 SOTA comparison (two layers, strictly separated)

- **Tier 1 (apples-to-apples)**: b0/b1/b2 (+ b3/b3u/b4/b5) reproduced under the
  identical protocol — these ARE the main table (reused from `pivot_results__s3.json`).
- **Tier 3 (literature, separate table, NOT directly comparable)**: BR-ASR
  (B-WER 2.8%/7.1% @ N=2000, SpeechLLM, natural-occurrence LibriSpeech),
  AFG-Bias (relative CER −51.0% FireRedASR, AISHELL-family Chinese),
  EHRA (retrieval+filter, AISHELL), PARCO (arXiv 2509.04357, AISHELL-1 CER 4.22%).
  Different datasets/base models/protocols/metric conventions — comparability
  caveats mandatory (source: `docs/PIVOT_LITERATURE_CONTEXT.md`, verified 2026-12-22).

## 3. Success criteria (pre-registered, falsifiable)

- **S1 (E2E trade-off)**: ∃ context-filtered method with hotword_recall ≥ 0.25
  (≥ 80% of b3u's 0.309) AND u_wer ≤ 0.45 (vs b3u 0.730, b0 0.182) → filtered
  injection dominates gate-only on the precision-recall trade-off.
- **S2 (NM-A2)**: context-based disambiguation accuracy > 0.5 (chance) and ≥
  phonesim-hybrid; if both ≈ 0.5 → report "in-protocol near-miss selection is at
  chance" plainly.
- **S3 (NM-B)**: LM-cloze ranking accuracy > 0.65 AND > phonesim ranking
  (phonesim cannot rank contextual fit — expected ≈ 0.5). Confirms 「语言消歧」
  in the informative-context regime.
- **S4 (honest boundary)**: LM-only selection (b9) ≈ chance in random-background
  protocol (pilot AUC 0.53) — reported as the protocol's structural boundary,
  with the NM-B contrast as evidence that the LM mechanism itself works.
- **S5 (comparison vs independent; user directive 2026-12-22)**: the
  comparison-based family (b) beats independent scoring (a) on near-miss
  disambiguation (NM-A2 injection accuracy and/or the pairwise spoken-winner
  metric > 0.5); if neither exceeds chance, report plainly that in-protocol
  w-vs-w′ linguistic comparison is at chance (random background carries no
  disambiguating information) while NM-B shows where it does work.

**Pre-registered predictions** (anti post-hoc): P1 b9/b6 ≈ dominated by trace
component; P2 b8 keeps recall ~0.20–0.28 at u_wer ≪ 0.73; P3 NM-B LM ≫ phonesim;
P4 NM-A1 leakage unavoidable at this gate operating point. Any falsation is
recorded as-is.

## 4. Statistical protocol

- ≥3 seeds for all headline cells; mean ± std across seeds.
- Paired item-level bootstrap (2000 resamples, percentile 95% CI) for
  context-vs-gate-only and context-vs-phonesim contrasts (same items/order).
- Calibration discipline: all thresholds (θ_ctx, λ, k chosen on cal) fitted on
  `pivot_cal` (GATE-block words, utterance-disjoint) — never on e2e sets.
- Artifacts: tidy CSV/JSON (method, config, metric, value, ci/std) under
  `outputs/experiments/context_e2e/` + `context_summary.md` for the parent's
  tables/figures.

## 6. Status (live log)

- ✅ **Pilot signal analysis** (2026-12-22, server GPU1): cloze-LM selection AUC
  0.53 (chance; random-background protocol), phonesim trace AUC 0.64,
  P(true ∈ top-20 psim) = 0.987; semantic probe (masked-LM cloze on 16
  hand-built contrastive sentences) 12/16.
- ✅ **Implementation**: `context_scorer.py` (16 unit tests green, full suite
  267 passed), `build_nearmiss_e2e.py` (NM-A 240 items / 50 curated pairs,
  NM-B 60 sentences / 30 pairs), `run_context_e2e.py` (stages lmcal/e2e/
  nearmiss; comparison family b11/b12/b13 + NM analogues + pairwise
  w′-vs-w counterfactual metric), `analyze_context.py`.
- ✅ **Smoke runs**: full pipeline verified end-to-end (tag smoke/smoke2).
- ✅ **lmcal (full, gate words)**: candidate AUC cloze 0.4717 / psim 0.5816 /
  fused 0.5677; θ_fused@5% = 1.2421 (cal TPR 0.170).
- 🔄 **Full runs launched** (2026-12-22 ~11:40 server time, GPU1, parallel):
  `--stage e2e` (3 seeds × N∈{0,100} × b6–b13 + k/weights/K-window ablations)
  and `--stage nearmiss` (NM-A 240 × A1/A2 × 3 seeds × 9 methods; NM-B 60).
  Logs: `logs/ctx_full_e2e.log`, `logs/ctx_full_nm.log`.
- ✅ **Full runs COMPLETE** (2026-12-22 ~13:10 server time). Headline numbers
  (3-seed mean, N=100): b3u gate-only recall 0.309 / u_wer 0.730 / overall
  0.367; context-filtered: b12_ctx_cmpnm 0.199/0.485/0.246 (best context
  recall), b8_pstopk 0.165/0.344/0.184, b10_randtopk 0.140/0.231/0.141,
  b6 0.144/0.297/0.168, b9_lmtopk 0.129/0.272/0.155 (≈ random control →
  LM-only selection at chance, as piloted). NM-A: gate fires on w′ audio
  (detect 0.929, RC1 confirmed); A2 injection-level disambiguation: b12
  0.454 vs independent ≤0.129 vs inject-all 0.0; pairwise spoken-winner
  (score-level counterfactual): cloze 0.554 / psim 0.621 / fused 0.667
  (chance 0.5). NM-B (informative context): head-to-head cloze 0.917,
  psim 0.983 (clean transcripts make verbatim trace decisive — pre-registered
  P3 falsified, reported as-is); masked-probe semantic ability 12/16.
  Criteria: S1 FAIL, S2 FAIL (0.454 < 0.5 injection-level), S3 FAIL as
  written (top-1 cloze 0.20 < psim 0.98; pairwise cloze 0.917 < psim 0.983),
  S4 INFO (confirmed), S5 PASS (comparison ≫ independent).
- ✅ **Artifacts**: `outputs/experiments/context_e2e/` — context_e2e_results
  .json (+tidy CSV), nearmiss_results.json (+tidy CSV), context_analysis.json
  (tables + paired bootstrap CIs + criteria), context_cal_summary.json,
  context_summary.md. Full run logs + caches remain on the server.

## 7. Honest boundaries (what this can and cannot claim)

1. Random-background insertion ⇒ background semantics carry no hotword info;
   "LM context disambiguation" CANNOT beat phonetic-trace matching there. The
   contribution is the rigorous delineation + the filtered-injection win (if S1
   holds) + NM-B evidence that language disambiguates when informative.
2. NM-A w′-insertion audio: gate fires by RC1 construction; no verified-stage
   method can be expected to suppress w-leakage perfectly.
3. NM-B is a controlled synthetic probe (templates + clean TTS): directional
   evidence, not a benchmark number.
4. The acoustic gate (Mode A) is unchanged; all gains/losses are attributable to
   the word-selection stage.