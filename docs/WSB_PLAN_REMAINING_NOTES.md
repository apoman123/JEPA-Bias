# WSB Plan Remaining Notes — Agent D (2026-12-28)

> **Scope**: the user-approved remaining pivot-plan items ("plan剩餘的也都做",
> 2026-12-28): WS-C C2.1-C2.5 + C3.4, WS-B B1.2. Execution order: CPU/light
> first, GPU-medium per the memory rules (nvidia-smi + ps before every GPU
> job; light ≤10GB when used <60GB; ≥20GB only when used <40GB and no
> pretrain_encoder/wsd in ps). This file is the per-item record: methods,
> results, boundaries, runbook. The plan file itself is NOT edited (parent
> owns ticks); commits are local-only (parent pushes).
>
> **Status table** (final statuses at the bottom of this file):
>
> | item | status | artifact root |
> |---|---|---|
> | C3.4 conformal LTT/CRC | DONE | outputs/experiments/conformal_threshold/ |
> | C2.5 registry hygiene | DONE | src/jepa_bias/benchmarks/registry.py |
> | C2.3 CTC first-pass comparison | DONE | outputs/experiments/ws2/ctc_firstpass/ |
> | C2.4 zh LM parity | DONE | outputs/experiments/ws2/zh_lm/ |
> | C2.4 zh CTC spotter + gates | DONE (acquired + wired + evaluated) | outputs/experiments/ws2/zh_ctc/ |
> | C2.1 LM arm enhancement | DONE | outputs/experiments/ws2/lm_beta_en/ |
> | C2.2 prefix-trie boosting | DONE (measured null on FA-suppression — see §) | outputs/experiments/ws2/trie_boost/ |
> | B1.2 AED dyn_vocab | DONE (acquired + wired + evaluated) | outputs/experiments/wsb_aed/ |

---

## C3.4 — Conformal LTT/CRC threshold selection

**Ask** (plan §5 C3.4, stretch; NOVELTY_VERIFICATION §7.2 recommendation (a)):
give the "guarantee" language distribution-free backing on the existing gate
score arrays; state the exchangeability assumption; evaluate coverage of the
target-FPR guarantee + threshold tightness vs the current rank fallback
(the tie-mass overshoot problem: recorded +0.0125 ZH v2zh / +0.025 wsdS1 at
`jepa_utt_n100`).

**Citations (verified against arXiv metadata 2026-12-28 — the task memo's
attributions did not match and are corrected here)**:
- LTT = Angelopoulos, Bates, Candès, Jordan, Lei, "Learn then Test:
  Calibrating Predictive Algorithms to Achieve Risk Control",
  arXiv:2110.01052 (Theorem 1: FWER-controlled valid p-values give
  P(sup R ≤ α) ≥ 1−δ). The memo's "Lei et al. 2013" does not match any LTT
  paper found (Lihua Lei is a co-author of the verified reference).
- CRC = Angelopoulos, Bates, Fisch, Lei, Schuster, "Conformal Risk Control",
  arXiv:2208.02814 (2022). The memo's "Cohen et al. 2022" does not match the
  verified author list.

**Method** (NEW `src/jepa_bias/eval/conformal_threshold.py`; 18 unit tests,
`tests/unit/test_conformal_threshold.py`):
- Setup: calibration negatives m, loss L_i(t) = 1[s_i ≥ t] (false accept),
  risk R(t) = FPR(t) monotone non-increasing in t (CRC/LTT monotone machinery
  applies). Candidates Λ = unique negative scores.
- `conformal_rank_threshold` (NEW rule): k = ⌊α(m+1)⌋, threshold = largest
  candidate t with #{neg ≥ t} ≤ k (tie-aware: a tie group straddling k is
  excluded entirely). Calibration FPR ≤ k/m (the O(1/m) CRC-style slack);
  deployment bound EXACT k/(m+1) ≤ α in the atomless case (rank of the
  exchangeable test point among m+1 is uniform); tie-aware (k+1)/(m+1)
  verified by Monte Carlo (`mc_conformal_coverage`) and exact under iid
  jitter (randomized conformal). Infeasible → inert sentinel (conservative,
  never overshooting).
- `ltt_threshold` (NEW rule): exact-binomial p-value p(t) = P(Bin(m, α) ≤ k_t)
  (valid for H_t: R(t) ≥ α; one-sided exact test, size maximized at R = α);
  ascending scan = the FIXED-SEQUENCE procedure of LTT §2.3 (p-values are
  monotone in t here; Bonferroni over a fine grid is provably powerless —
  even k_t=0 can fail δ/|Λ| — so no division by default; `bonferroni=True`
  variant kept). Guarantee: P(R(t̂) ≤ α) ≥ 1−δ (MC-verified).
- `crc_monotone_select`: general CRC for monotone loss matrices (the 0/1
  false-accept specialization reduces to the strict rule with an O(1/n)-tight
  expected-risk bound — stated, not re-derived).
- Saturation resolution: `disc_prob = sigmoid(disc_logit)` saturates to 1.0
  in float32 for logits ≥ ~16.6 — the tie mass is a TRANSFORM ARTIFACT;
  `disc_logit` is atomless (1800 unique values in gate2). Threshold selection
  is invariant under strictly monotone reparametrization → resolve in RAW
  space (`resolve_saturated_threshold` maps back for prob-space artifacts).
- Exchangeability assumption (stated in the module docstring): calibration
  and deployment gate items must come from the same (audio, hotword)
  distribution; the cross-TTS slices are the empirical stress test (§Results).

**Results** (`experiments/run_conformal_threshold.py`, server run;
`outputs/experiments/conformal_threshold/{results.json,summary.md,summary.csv}`,
log `logs/planrem_conformal.log`; 49 gate2 tags × 5 score keys × 5 targets
(0.005-0.05) × 2 protocols {gate2-half-split (rng 7, the calibrate_and_report
protocol), 5-fold crossfit (rng 11)} × 4 rules {strict, rank, conformal,
ltt} + the 2 harness utt tags):

1. **Harness replication EXACT**: v2zh `jepa_utt_n100` rank overshoot
   +0.0125 (tie mass 9/400 = 2.25% > 1% target) and wsdS1 +0.025 (tie mass
   3.5%) reproduced from the cached calibration blobs; conformal/LTT/strict
   are inert (conservative) in the censored prob space — never overshooting.
2. **Word-level saturation pathology quantified**: `disc_prob` tie mass
   22-25% (verifier_p1_improved: 265/1200 negatives at 1.0) → prob-space
   rank rule overshoots to eval FPR 0.218 (EN) / 0.249 (ZH) at the 1%
   target) — catastrophic), while conformal/LTT abstain (FPR 0,
   TPR 0). Family aggregates (crossfit5, disc_prob): rank FPR 0.08-0.33
   across the 7 families vs conformal 0.000-0.004 (inert) — the saturation
   makes prob-space rank silently useless, conformal makes it visible.
3. **Atomless logit space restores exact control**: `disc_logit` conformal
   covers the target in both protocols (crossfit5 pooled eval FPR
   0.0083-0.0093 ≤ 0.01 at TPR ≈ rank's; EN p1: conformal 0.0083/0.0217 vs
   rank 0.0108 (overshoot)/0.0233; strict 0.0108 overshoot). LTT most
   conservative (logit-space FPR 0.0033-0.0045 vs conformal 0.0083-0.0093;
   prob-space LTT inert 0.000-0.002; TPR cost quantified) — the price of the
   high-probability (instead of exact-rank/expectation) guarantee.
4. **Marginal-vs-per-split semantics** (documented in tests): the conformal
   bound is MARGINAL over calibration draws (E[FA] = k/(m+1)); per-split
   realized rates fluctuate through t̂'s order-statistic noise — inherent to
   data-dependent thresholds. Deployment reporting uses held-out realized
   FPR (the crossfit protocol above), not per-split exactness.
5. **Cross-TTS exchangeability stress** (disc_logit, target 0.01): EN
   verifier_p1_improved conformal FPR 0.0294 on voice-shifted negatives vs
   0.0058 same-voice (5× drift — the exchangeability assumption is the
   BINDING constraint; a voice shift breaks it and the guarantee is
   conditional on it holding). ZH verifier_zh_p1: 0.0098 cross vs 0.0
   same-voice. Reported as-is; the paper's guarantee language must carry
   the exchangeability + voice-holdout caveat.

**Paper framing (the deliverable)**: the "guarantee" may now be phrased as
"calibrated empirical false-accept control with distribution-free conformal
backing (LTT/CRC-style threshold selection; exchangeability assumed; exact
k/(m+1) bound in the atomless case, O(1/m)-slack calibration FPR, MC-verified
tie-aware bound)" — PROVIDED the operating statistic is atomless (logit
space) or the tie mass fits the target; at saturation the honest statements
are (a) the effective FPR floor = tie mass (min_feasible_target diagnostic),
(b) rank-rule overshoot reported as-is, (c) conformal abstention. Wiring
recommendation: the harness should store/threshold LOGITS (stored float32
probabilities are censored — logit(1.0) not recoverable — so prob-space
splits cannot be de-saturated retroactively); drop-in functions live in
`jepa_bias.eval.conformal_threshold` (compare_rules / conformal_rank_threshold
/ ltt_threshold).

**Boundaries hit**: stored prob artifacts are censored (fix = wire logits at
the harness level — parent decision, shared files untouched); per-split
exactness is not claimable (marginal guarantee only); LTT Bonferroni variant
powerless on fine grids (fixed-sequence default per LTT §2.3).

---

## C2.5 — Registry hygiene

All three sub-items DONE in `src/jepa_bias/benchmarks/registry.py`
(9/9 registry tests green):

1. **X-LANCE demotion decision**: Tier-1 "rerun" promise DEMOTED to Tier-3
   cite-only, with the decision documented in the registry note. Rationale:
   faithful rerun is infeasible under the frozen-backbone clause — the recipe
   (Yang/Ma/Gao/Zhang/Chen, "CTC-Assisted LLM-Based Contextual ASR", Proc.
   IEEE SLT 2024, doi:10.1109/slt61566.2024.10832154, arXiv:2411.06437 —
   verified) is a TRAINED stack (CTC-finetuned WavLM-Large encoder + trained
   projector + Vicuna-7B). Code IS public (MIT,
   github.com/X-LANCE/SLAM-LLM/tree/main/examples/contextual_asr — the old
   registry URL github.com/SLAM-LLM corrected). Mechanism coverage: the
   CTC-evidence gate family in-harness (ctc_ws_gate score gating +
   dvpa_conf_gate §2.3 activation + C2.3 first-pass variants); a
   frozen-backbone adapted filtering arm (off-the-shelf CTC spotter +
   2-gram/edit-distance filter + standard injection) stays a documented
   feasible extension if a reviewer asks. Their bias-list protocol = the
   Le-2021 rare+distractor family (N={100..2000}) — cross-referenced.
2. **Le-2021 code-note fix**: old note "Meta 未公開碼" corrected — verified
   2026-12-28: facebookresearch/fbai-speech (MIT; repo now ARCHIVED, default
   branch main; the paper's footnote-1 "master" path redirects) contains
   `is21_deep_bias`: evaluation-protocol assets ONLY (words/all_rare_words.txt
   1.8MB rare-word vocab; ref/ per-utterance bias lists with N={100,500,1000,
   2000} distractors from the 209.2K rare vocab — Wenet PR 1982 reuses
   these), NOT a runnable implementation (deep-biasing f_bias trains jointly
   with their internal Conformer-streaming RNN-T, unreleased). Full
   attribution added (Le/Jain/Keren/Kim/Shi/Mahadeokar/Chan/Shangguan/
   Fuegen/Kalinli/Saraf/Seltzer, IS 2021, arXiv:2104.02194,
   doi:10.21437/interspeech.2021-1566). Cross-ref: C2.2 prefix-trie
   constrained boosting = the designated frozen-backbone analog (audit
   §2.1(d)/§2.5 "one implementation could serve both fixes").
3. **Dyn Vocab attribution verification** (task-7/B1.2 coordination):
   re-verified 2026-12-28 against arXiv:2505.23077 metadata (Lin/Huang/
   Ren/Yang/Xie ✓ — matches the DVPA_ARM_NOTES citation block; numbers match
   the abstract verbatim per M1). Registry deviation range corrected
   "D1-D3" → "D1-D4" (the actuation deviation is D4 in DVPA_ARM_NOTES.md).
   B1.2 coordination note added to the registry: dyn_vocab.py's span-boost
   path is JEPA-Bias's OWN CTC/AED injection path (proposal §4.3 path b),
   NOT DVPA-attributed — DVPA attribution covers the §2.3 activation arm
   only; the AED wiring docs must keep this distinction (honored in §B1.2
   below).

---

## C2.3 — CTC faithful-gate variants: first-pass comparison

**Ask** (audit §2.2(b)): the CTC-WS paper's precision-relevant component the
incumbent arm omits is the GREEDY-COMPARISON false-accept suppression
("the spotted word only replaces the greedy counterpart in its frame interval
if it wins", Andrusenko et al. IS 2024, arXiv:2406.07096). Designated
natural analog: compare candidate CTC scores against FIRST-PASS (unbiased
Whisper) hypothesis presence, reusing the cached b0 first-pass hypotheses.

**Method** (NEW `experiments/run_ctc_firstpass.py`, CPU-only, light): reuses
the `ctc_e2e_s{seed}_n{N}__{set}.json` per-item CTC score caches +
`hyps_b0_{set}_n{k}__v2.json` first-pass caches; 3 seeds × N∈{100,500,1000,
2000} (12/12 cells; true-word-at-index-0 protocol verified 100%). Variants:
`ctc_only` (incumbent), `fp_exact`/`fp_fuzzy` (X-LANCE-style filtering;
edit distance ≤1 for len≥5), `ctc_and_fp` (the faithful conjunctive analog),
`ctc_and_not_fp` (conversion-relevant diagnostic). Plus a threshold sweep
(q 0.9-0.999 of the 1.29M-score anti candidate pool) for the tradeoff curve.

**Results** (`outputs/experiments/ws2/ctc_firstpass/{results.json,summary.md,
sweep.csv}`, log `logs/planrem_ctc_firstpass.log`):
- Deploy threshold (−3.87, 1% hybrid FPR): pos recall ctc 0.20-0.24 (matches
  the recorded block recall 0.15-0.21 — gate-level pass ≥ decode-level
  conversion ✓ consistent); **fp_fuzzy ceiling 0.1275-0.16** — the unbiased
  first pass MISSES ~86% of inserted hotwords ⇒ X-LANCE-style pure filtering
  is DOMINATED on this benchmark.
- `ctc_and_fp`: recall 0.05-0.084 (halved) but gate-level anti item-FA
  0.02-0.32 → 0.0-0.04 — the precision effect is real AT GATE LEVEL; the
  decode-level anti_fa is already 0.0 ⇒ **promotion to an e2e arm NOT
  justified** (documented; the audit's "optional faithful-gate variant"
  question is answered with measurements).
- `ctc_and_not_fp` = 0.15-0.1575: ~2/3 of gate fires are conversion-relevant
  (word absent from the first pass), ~1/3 confirmation — a recall-decomposition
  diagnostic for the paper.
- Sweep: recall ctc 0.32-0.59 (q 0.999-0.9) vs AND 0.085-0.098 — ctc-only
  dominates at every operating point; anti item-FA ctc 0.29-0.97 vs AND
  0.011-0.057.

**Verdict**: the faithful first-pass-comparison variant is measured and
dominated at the decode-FA operating point; its value is the decomposition
+ the quantified filtering ceiling (why score-based gating is the right family
for TTS-inserted audio). Boundaries: gate-level analysis only (no decode —
promotion deferred as not justified); fuzzy rule is character edit-distance
(EN; zh analog would need char-level matching).
---

## C2.4 — WS2 arms zh parity

**Ask** (plan §5 C2.4; audit §2.1(e)): zh LM arm (char-LM on AISHELL-1
train transcripts — "trivial to add"; the arm is EN-only) + zh CTC
(DVPA-ZH was blocked on a Chinese CTC spotter asset; if still unavailable →
explicit EN-only scope per the plan's allowance).

**Key enabler discovered**: the ZH v2 harness freezes **Whisper-large-v3**
as its ASR base (~5GB, light) — NOT FireRedASR — so the zh LM-arm parity
runs are light GPU work under the memory rules even while Agent A's chain
is in flight. Standalone runners (NO shared harness file edited while
Agent A's wsd chain is running): `experiments/run_ws2_zh_lm.py`,
`experiments/run_ws2_zh_ctc.py`.

### zh LM arm (DONE)

- **LM**: zh char n-gram LM (orders 1-4, Jelinek-Mercer interp 0.5 decay,
  add-alpha 0.5 — SAME recipe as the EN arm) over AISHELL-1 **train-split**
  transcripts only (hard split filter: 120,098 train texts; 21,502
  non-train excluded — the harness backgrounds come from aishell_test
  segments, so dev/test must never enter the LM), 4,230-char vocab, 2,500
  pool words scored. Cache: `outputs/experiments/ws2/zh_lm/
  lm_word_scores_zh.json` (+ lm_build.json provenance).
- **β selection (anti-inclusive, mirrors the C2.1 protocol)**: 60 pos /
  60 anti @ n_bias=50, grid {1,2,4,8,12,16,24,32}, criterion F1−anti_fa:
  selected **β=4.0 (NOT at grid boundary)**; curve: F1 0.417/0.417/0.433/
  0.205/0.047/0.044/0.017/0.017, anti_fa 0/0/0/0.067/0.417/0.383/0.383/
  0.383 — the zh char-LM prior is much stronger than EN's (F1 ~0.43 vs
  ~0.25) and FA explodes at β≥8.
- **Full-set e2e** (harness protocol N∈{0,100}, 400/300, seed 20261221,
  β=4 magnitude-matched): N=0 recall 0.63 (= always_boost N=0 exactly —
  at N=0 both inject only the true word at the same magnitude, identical
  decode ✓ sanity); N=100 recall 0.3025 / F1 0.3025 / anti_fa 0.01.
- **Comparison vs recorded zh arms (N=100)**: LM β=4 0.3025/0.01 vs
  always_boost 0.47/0.0033 vs jepa_utt_gate 0.44/0.0 vs jepa_word_gate
  0.3475/0.0 vs car gates 0.305/0.0 vs no_gate 0.3025/0.0.
  **Honest reading**: the LM-weighted arm adds ~zero recall over no_gate
  at N=100 on zh — the LM prior down-weights exactly the RARE hotwords
  that need boosting (relative weights P(w)/max_list P(w), floor 0.05),
  while uniform always_boost converts more (0.47). The ungated-boosting
  family contrast (the paper's motivation) holds; the LM-weighting variant
  is the weaker member on zh. b_wer/u_wer/overall_wer came back None for
  the LM arm rows (evaluate_block_zh b/u-CER attribution needs the gate
  injection lists — LM arm passes None; recall/F1/anti_fa are the complete
  comparison metrics here; noted as a metric-boundary, not a failure).
- Artifacts: `outputs/experiments/ws2/zh_lm/{lm_build.json,select.json,
  e2e.json,summary.md,beta_curve.csv}`; logs `logs/planrem_zh_lm*.log`.

### zh CTC spotter availability (RESOLVED — acquired + wired)

**Finding**: the blocker is resolved at the asset level. Inventory check
(2026-12-28): no zh CTC model on the server (models/: wav2vec2-base-960h
EN, whisper-large-v3; /data/apoman/models/: FireRedASR-LLM-L, Qwen2; HF
cache: none zh-CTC). Candidate verified: `jonatasgrosman/wav2vec2-large-
xlsr-53-chinese-zh-cn` (Common Voice zh, CTC) — vocab.json fetched and
inspected BEFORE download: **character-level CJK** (3,439 CJK tokens of
3,503; 的/是/人/工/智/能 present) — suitable for char-level CTC word
spotting of zh hotwords; blank = <pad> = id 0 (same convention as the EN
960h spotter). Downloaded via hf-mirror (server-side resolve verified;
1.26GB; `models/wav2vec2-large-xlsr-53-chinese-zh-cn/`, log
`logs/planrem_xlsr_dl.log`).

**Wiring** (`experiments/run_ws2_zh_ctc.py`): both zh CTC-evidence gates on
ONE forward pass per item — (1) `ctc_score` = the incumbent ctc_ws_gate
analog (blank-aware Viterbi alignment, per-char length-normalized);
(2) `dvpa_conf` = Lin et al. IS 2025 §2.3 activation proper (best-path log
confidence − log k_i, length-scaled threshold — the DVPA mechanism, now
unblocked on zh). Disciplines mirror EN: hybrid-style calibration (zh cal
items × 21 candidates via build_cal_candidate_lists_zh, HYBRID_SEED),
negative pool = all candidates except present@0, raw-quantile threshold at
DEPLOY_FPR=0.01 (condition alignment with the CAR word gate / ctc_ws_gate /
dvpa arms); sanity gates (blank-scan decode CER, pooled query-vs-distractor
AUC, per-item spoken-vs-random control AUC ≥ 0.65); OOV chars floored
(never fire) + counted. DVPA deviations D1-D4 per DVPA_ARM_NOTES.md apply
(the zh spotter is off-the-shelf, D1 role).

**Calibration results** (`outputs/experiments/ws2/zh_ctc/cal.json`):
blank_id=0 (scan-verified), vocab 3,503; pool OOV 44/2,500 words (floored,
never fire); sanity AUC (pooled query-vs-distractor) 0.7349; per-item
control AUC 0.7409 (gate ≥0.65 PASS); thresholds ctc_score ≥ −9.2431 /
dvpa log_tau = −19.8757.

**e2e results** (harness protocol N∈{0,100}, 400/300, seed 20261221,
Whisper-zh decode via harness convention + `evaluate_block_zh`;
`outputs/experiments/ws2/zh_ctc/{e2e.json,summary.md}`, log
`logs/planrem_zh_ctc_e2e.log`):

| N | variant | recall | F1 | anti_fa |
|---|---|---|---|---|
| 0 | ctc_score | 0.48 | 0.4641 | 0.0 |
| 0 | dvpa_conf | 0.455 | 0.4446 | 0.0 |
| 100 | ctc_score | 0.4475 | 0.434 | 0.0 |
| 100 | dvpa_conf | 0.43 | 0.4196 | 0.0 |

Recorded zh-arm context (N=100): no_gate 0.3025/0.0; always_boost
0.47/0.0033; jepa_utt_gate 0.44/0.0; LM β=4 (C2.4 above) 0.3025/0.01.
**Reading**: the zh CTC-score gate lands at ≈ always_boost's recall
(0.4475 vs 0.47) with HALF the anti_fa (0.0 vs 0.0033) and ≈ jepa_utt
gate's recall at zero FA — the CTC-evidence family is competitive on zh
where it was weak on EN (EN ctc_ws_gate recall 0.15-0.21 vs the EN
960h spotter; the honest asymmetry: xlsr-53-chinese-large is a far
stronger spotter than wav2vec2-base-960h was for EN — spotter strength,
not language, drives the gate's ceiling; stated for honesty). The DVPA
§2.3 activation arm tracks the score gate within noise (0.43 vs 0.4475)
under the same frozen-backbone deviations (D1-D4).

**Scope note**: the EN-only fallback allowance was NOT needed for the
asset; the zh CTC gates now run on the same protocol as EN. The zh DVPA
arm remains a §2.3-activation representative under frozen-backbone
deviations (D1-D4), claim-scoped exactly as docs/DVPA_ARM_NOTES.md §Claim
scope mandates (no "beats DVPA" claim; paper numbers not comparable).

---

## C2.1 — LM arm enhancement: beta grid + anti-inclusive selection + magnitude match

**Ask** (audit §2.1(b)+(c)): extend the β grid beyond 8 (the incumbent
selected β=8.0 AT THE GRID BOUNDARY, F1 still rising: .133/.167/.167/.336);
select on a subset with enough anti items for anti_FA to be informative (the
incumbent 30 pos/15 anti @ n_bias=10 had anti_FA=0 everywhere → the criterion
degenerated to F1-max); report β-sensitivity; magnitude-match (α=4 for all
arms) or report recall-vs-FA curves per method (the 2× magnitude mismatch:
the LM arm's N=0 recall 0.69 "exceeded" always_boost's 0.3375 purely via
2× boost).

**Method** (NEW `experiments/run_ws2_lm_beta.py`; EN track):
- Selection: 60 pos / 60 anti (anti-inclusive) @ n_bias=50, seed 31, grid
  {1,2,4,8,12,16,24,32}, criterion = hotword_f1 − anti_false_accept (tie-break
  F1) — same criterion as the incumbent, now on an informative subset.
- Full-protocol magnitude-match run: β=4.0 (= ALPHA_GATE_DEFAULT, the
  magnitude every gated arm injects at) over N∈{0,100,500,1000,2000}, seed
  20261221, full 400/300 sets, ws2 bias-list protocol; β=8.0 rows are cache
  hits (the recorded runs) = free same-protocol reproduction; decode caches
  follow the ws2 `ws2lm` naming (no collisions).

**Results** (`outputs/experiments/ws2/lm_beta_en/{select.json,full.json,
summary.md,beta_curve.csv}`, log `logs/planrem_lm_beta.log`):

β sensitivity (selection subset, anti-inclusive):

| β | F1 | recall | anti_fa |
|---|---|---|---|
| 1 | 0.1667 | 0.1667 | 0.0 |
| 2 | 0.1667 | 0.1667 | 0.0 |
| **4** | **0.25** | 0.25 | **0.0** |
| 8 | 0.2311 | 0.35 | 0.0167 |
| 12 | 0.1248 | 0.40 | 0.1167 |
| 16 | 0.0569 | 0.2667 | 0.35 |
| 24 | 0.0554 | 0.20 | 0.3833 |
| 32 | 0.0364 | 0.1333 | 0.3833 |

**Selected β = 4.0, NOT at the grid boundary** (the boundary-selection
disclosure of C1.3 is resolved: the optimum is interior once anti_FA is
informative). recall rises with β (0.167→0.40 @12) while anti_fa explodes
beyond 8 (0→0.383 @24-32) — the classic boosting tradeoff, now measured.

Full-protocol magnitude-match (recall / anti_fa / F1):

| N | β=4 (α-matched) | β=8 (recorded) |
|---|---|---|
| 0 | 0.3375 / 0.0 / 0.2803 | 0.69 / 0.0 / 0.2021 |
| 100 | 0.2375 / 0.0 / 0.2253 | 0.4025 / 0.0 / 0.2511 |
| 500 | 0.248 / 0.0 / 0.2389 | 0.328 / 0.01 / 0.2161 |
| 1000 | 0.2467 / 0.0 / 0.2467 | 0.28 / 0.02 / 0.2238 |
| 2000 | 0.19 / 0.0 / 0.19 | 0.26 / 0.07 / 0.2018 |

**Magnitude-mismatch verdict** (audit §2.1 point 4): the N=0 "ceiling
exceedance" (0.69 vs always_boost 0.3375) is a pure 2×-magnitude artifact —
at β=4 the LM arm's N=0 recall is **0.3375 = always_boost's 0.3375 exactly**
(identical injection: true word only, same magnitude → identical decode, a
built-in sanity check). β=8 buys recall (+0.03…+0.35 across N) at rising
anti_fa (0→0.07 @2000); β=4 holds anti_fa=0.0 at every N. Cross-arm recall/
B-WER comparisons in the paper must state the operating magnitude per arm
(or use these curves); the recorded β=8 numbers remain valid as the
higher-magnitude point of the curve. Extension row (for the C2.2 trie
comparison): unconstrained β=12 @ N=100 = 0.405 / 0.0867 / F1 0.1601 /
b_wer 2.07 (`full.json` beta_12, via `--betas 12 --full-n-sweep 100`).

**zh side**: the same protocol ran for zh (C2.4 above) — selected β=4.0
(also interior), FA explodes at β≥8 (0.067→0.417); the zh LM prior is
stronger (subset F1 ~0.43) but full-set N=100 recall adds ~zero over no_gate
(the LM prior down-weights rare hotwords — documented reading).

---

## C2.2 — Prefix-trie-constrained boosting (+ Le-2021 trie analog)

**Ask** (audit §2.1(d)): "Strongest form: prefix-trie-constrained boosting on
the Whisper logits processor (track per-item generated prefix; feasible,
moderate effort) as a `lm_boost_constrained` variant arm" + the Le-2021 trie
analog comparison (C2.5 note: "one implementation could serve both baseline
fixes").

**Mechanism** (NEW `src/jepa_bias/integration/trie_boost.py`, 8 unit tests):
the decode-time logits analog of the Le-2021 trie query (h_start/h_continue
activation vectors over WordPiece sequences):
- **ENTRY** (h_start): a word's first token(s) boosted unconditionally at
  every step — both the bare and space-prefixed BPE variants registered
  (Whisper distinguishes `cloud` from `" cloud"`), so the word can always
  START (recall mechanism preserved).
- **CONTINUATION** (h_continue): token j≥1 of a word boosted ONLY when the
  generated-token tail matches that word's first j tokens (decoder committed
  to the word's prefix) — rare subword ids cannot be sampled mid-sentence
  unless the word actually started (the Harding23/TurboBias FA-suppression
  mechanism; the incumbent arm boosts every subword id at every step —
  audit deviation #2, observed anti_FA 0.01→0.023→0.05 at N=500→1000→2000).
- Le-2021 correspondence + deviations: their deep biasing injects a TRAINED
  projection f_bias into the RNN-T joiner/NNLM (out of frozen-backbone
  scope — documented deviation, D-role per DVPA_ARM_NOTES.md style);
  actuation here is the harness-standard sparse logits fusion. Their
  reported numbers are their protocol (registry ⚠ marker) — the comparison
  is mechanism-level, plus their public eval assets (is21_deep_bias
  rare+distractor lists, N={100..2000} — the C2.5 registry note).
- Implementation: `TrieConstrainedLogitsProcessor` (HF LogitsProcessor;
  per-row tries; prompt width captured on first call; greedy only — beam
  search would expand rows and misalign per-row tries, documented
  limitation); per-step cost O(K) suffix-tuple dict lookups (K = max word
  token length) via a prefix map keyed by (j, token-tuple).

**Results** (`experiments/run_ws2_trie_boost.py`; EN harness protocol,
seed 20261221, full 400/300 sets; `outputs/experiments/ws2/trie_boost/
{results.json,summary.md}`, log `logs/planrem_trie.log`). Same-protocol
unconstrained lm rows from C2.1 (`lm_beta_en/full.json`; β=12@N=100 added
via the runner's `--betas` extension with merge semantics):

| run (N=100 unless noted) | recall | anti_fa | F1 | b_wer |
|---|---|---|---|---|
| trie lm_weights β=4 | 0.23 | 0.0 | 0.2178 | 0.7975 |
| unconstrained lm β=4 (C2.1) | 0.2375 | 0.0 | 0.2253 | 0.7925 |
| trie lm_weights β=8 | 0.41 | 0.0 | 0.2488 | 1.2725 |
| unconstrained lm β=8 (C2.1) | 0.4025 | 0.0 | 0.2511 | 0.965 |
| trie lm_weights β=12 | 0.42 | 0.1033 | 0.1685 | 2.07 |
| unconstrained lm β=12 | 0.405 | 0.0867 | 0.1601 | 2.07 |
| trie uniform β=4 | 0.325 | 0.0 | 0.2735 | 1.005 |
| trie lm_weights (N=500, β=4) | 0.244 | 0.0 | 0.2349 | 0.768 |

**Verdict — measured null on the FA-suppression hypothesis** (the audit's
"strongest form" question answered with measurements, not assumption):
- At matched magnitudes the prefix constraint is **recall- and
  FA-neutral** (β=4: −0.0075 recall, FA 0/0; β=8: +0.0075, FA 0/0; β=12:
  +0.015 recall / +0.0166 FA — the latter ≈ 5 items of 300 anti items =
  single-seed noise; b_wer IDENTICAL 2.07/2.07 at β=12).
- The predicted TurboBias/Harding23-style FA suppression did NOT
  materialize. Failure analysis (documented for the paper): (a) at high
  magnitudes FA is driven by **ENTRY over-boosting** — common first-token
  subwords carry β×weight unconditionally at every step, which
  continuation-gating cannot fix; (b) post-entry, the gated continuations
  make distractor words complete MORE reliably (stray-token noise removed)
  — which can nudge FA up, not down; (c) a faithful entry gate would
  condition on boundary context (boost w[0] only where a word may start) —
  this implementation boosts entry unconditionally to preserve recall
  without context modeling; a boundary-gated-entry variant is documented
  future work if a reviewer asks.
- **The LM prior — not the constraint — is the recall limiter**: under the
  constraint, uniform weighting beats LM-weighted (0.325 vs 0.23 recall at
  β=4; best F1 among trie variants 0.2735) and matches the recorded
  always_boost arm (0.32) — the constraint removes the FA penalty that
  made unweighted boosting risky, so uniform becomes viable. (Same
  down-weighting-rare-hotwords mechanism as the zh LM finding, C2.4.)
- **Value delivered**: (1) quantification that the incumbent's high-β FA
  rise is entry-driven and NOT fixable by continuation gating; (2) the
  uniform-recovers-recall finding; (3) a tested, reusable Le-2021-trie-query
  analog implementation (`trie_boost.py`, 8 unit tests); (4) an honest
  negative result against the audit's hypothesis — no promotion case for
  `lm_boost_constrained` as an arm at matched magnitudes.

---

## B1.2 — FireRedASR-AED family: acquisition + injection wiring + zh eval

**Ask** (plan §4 B1.2): AED family (FireRedASR-AED) dynamic vocabulary /
span boosting reusing the dyn_vocab.py path; availability check; attribution
verification (task-2/C2.5 link); evaluate on the zh harness.

**Acquisition**: FireRedASR-AED-L (1.1B, Apache-2.0) was NOT on the server.
Downloaded via the established resilient pattern (NEW
`scripts/aed_download_resilient.sh` — hf-mirror, per-file curl -C - resume +
in-flight speed-limit abort + outer retry loop + size verification, copied
from wsb_download_resilient.sh): `model.pth.tar` 4.68GB + dict.txt +
train_bpe1000.model + cmvn.ark/txt + config.yaml → `/data/apoman/models/
FireRedASR-AED-L/` (log `logs/planrem_aed_download.log`, ALL_DONE 03:47Z).
The local FireRedASR package (/home/apoman/FireRedASR) supports asr_type
"aed" natively. **Load + decode smoke PASSED** (NEW
`experiments/afg_aed_smoke.py`): AISHELL-1 dev char CER **0.0083**, peak
VRAM **4.74 GiB**, ~0.7s/utt greedy — light under the memory rules.

**Wiring decision (documented boundary)**: the AED decoder is
autoregressive (Conformer encoder + Transformer decoder, batch_beam_search),
NOT CTC — the dyn_vocab.py SPAN-BOOST functions actuate on (T, V) CTC
logits and do not apply to AED decoding directly; they remain the CTC-base
actuation path (§4.3 path b). The zh CTC posteriors the DVPA/span mechanisms
need are now available via the C2.4 spotter (that track runs in
`run_ws2_zh_ctc.py`). For the AED family the reusable injection semantics
are the gate-delegated sparse logits fusion (the B1.1/B1.3 pattern):
verified hotword token ids carry an additive bonus on the decoder's
per-step logits. Implementation: a forward hook on `decoder.tgt_word_prj`
adds the per-item bias matrix in-place before the step's log_softmax —
NO third-party package files edited (hook registered/deregistered per
batch); greedy only (beam>1 would need bias-row replication — documented).
`decode_max_len=128` (harness max_new_tokens convention) caps beam-cache
growth (decode_max_len=0 → maxlen=encoder length accumulated ~32GB and
OOM'd the gated arm at N=100 on a contended GPU — fixed + documented).

**Attribution (C2.5/task-2 link)**: this arm is JEPA-Bias's OWN injection
path on the AED family (proposal §4.3a logits fusion) — NOT the DVPA
mechanism (Lin et al. IS 2025 §2.3 activation, which needs CTC path
confidences); the registry note + runner docstring + module headers carry
the distinction verbatim (C2.5 item 3).

**Results** (`experiments/run_wsb_aed_zh.py`; zh harness protocol N=100,
seed 20261221, full 400/300 sets; gated injection = PRODUCTION JEPA
word-gate lists — `injection_lists("jepa_word_gate", ...)` on the cached
e2e disc/CAR scores + `compute_gate_thresholds_zh` resolutions, cache-only;
18,071 words fired over 400 pos items = the harness word-gate's own
high-fire behavior, reproduced by construction). `outputs/experiments/
wsb_aed/{results.json,summary.md}`, log `logs/planrem_aed_zh.log`:

| arm | recall | anti_fa | overall_cer |
|---|---|---|---|
| aed_no_gate | 0.265 | 0.0 | 0.1455 |
| aed_always_boost (α=4) | 0.3725 | 0.0033 | 0.1463 |
| aed_jepa_word_gated | 0.315 | 0.0 | 0.1576 |

**Backbone contrast vs the recorded Whisper-base zh arms (N=100)**: AED
no_gate 0.265 < Whisper no_gate 0.3025; AED always_boost 0.3725 < Whisper
always_boost 0.47 — FireRedASR-AED-L is the WEAKER zh base on this
insertion benchmark (labelled backbone contrast, NOT a same-base
head-to-head; the injection-path delta is what B1.2 measures: +0.1075
recall at anti_fa 0.0033 for always_boost on AED, +0.05 at anti_fa 0.0 for
the production word-gated lists — the fusion path works on the AED family).
CER deltas: +0.0008 (always_boost) / +0.0121 (gated, more words injected)
over no_gate's 0.1455 — modest background cost at these magnitudes. The
gated arm's zero anti_fa vs always_boost's 0.0033 shows the gate delegating
precision as designed; its recall (0.315) sits between no_gate and
always_boost because the harness word-gate fires on ~45% of candidates
(high-fire by construction — the utt-gate family exists precisely because
the word-gate is precision-weak here; recorded for honesty, not tuned).

---

## Runbook (reproduction, server-side)

All commands from `~/JEPA-Bias` with `CUDA_VISIBLE_DEVICES=1` and the
absolute venv python (`~/JEPA-Bias/.venv-gpu/bin/python`). GPU discipline:
`nvidia-smi -i 1` + `ps aux | grep pretrain_encoder` before launching;
light jobs (≤10GB) when used <60GB. Logs: `logs/planrem_*.log`.

```bash
# C3.4 conformal (CPU-only; reads gate2 npz artifacts + harness cal caches)
.venv-gpu/bin/python experiments/run_conformal_threshold.py \
    > logs/planrem_conformal.log 2>&1

# C2.3 CTC first-pass comparison (CPU-only; reuses ctc_e2e + b0 caches)
.venv-gpu/bin/python experiments/run_ctc_firstpass.py \
    > logs/planrem_ctc_firstpass.log 2>&1

# C2.4 zh LM parity (light; AISHELL-1 arrow train split must exist)
.venv-gpu/bin/python experiments/run_ws2_zh_lm.py --stage lm   \
    > logs/planrem_zh_lm.log 2>&1
.venv-gpu/bin/python experiments/run_ws2_zh_lm.py --stage select --seeds 20261221 \
    > logs/planrem_zh_lm_select.log 2>&1
.venv-gpu/bin/python experiments/run_ws2_zh_lm.py --stage e2e  --seeds 20261221 \
    --n-sweep 0,100 > logs/planrem_zh_lm_e2e.log 2>&1

# C2.4 zh CTC (spotter download once, then cal + e2e; light)
bash -c 'mkdir -p models/wav2vec2-large-xlsr-53-chinese-zh-cn && cd models/wav2vec2-large-xlsr-53-chinese-zh-cn && for f in config.json preprocessor_config.json vocab.json special_tokens_map.json pytorch_model.bin; do curl -sL -C - --retry 8 --retry-delay 5 -O "https://hf-mirror.com/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn/resolve/main/$f"; done'
.venv-gpu/bin/python experiments/run_ws2_zh_ctc.py --stage cal --seeds 20261221 \
    > logs/planrem_zh_ctc.log 2>&1
.venv-gpu/bin/python experiments/run_ws2_zh_ctc.py --stage e2e --seeds 20261221 \
    --n-sweep 0,100 > logs/planrem_zh_ctc_e2e.log 2>&1

# C2.1 EN beta grid + magnitude match (light-medium; ~40 min full stage)
.venv-gpu/bin/python experiments/run_ws2_lm_beta.py --stage all --seeds 20261221 \
    > logs/planrem_lm_beta.log 2>&1

# C2.2 trie-constrained boosting (light; ~1 h with the beta sweep)
.venv-gpu/bin/python experiments/run_ws2_trie_boost.py --seeds 20261221 \
    --n-sweep 100,500 > logs/planrem_trie.log 2>&1

# B1.2 AED (download once; smoke; then zh eval ~10 min per arm)
bash scripts/aed_download_resilient.sh > logs/planrem_aed_download.log 2>&1
.venv-gpu/bin/python experiments/afg_aed_smoke.py
.venv-gpu/bin/python experiments/run_wsb_aed_zh.py --seeds 20261221 \
    --n-sweep 100 > logs/planrem_aed_zh.log 2>&1
```

Cache/concurrency notes: all hypothesis caches are file-keyed under
`outputs/experiments/{ws2,v2_ws3_bilingual}/cache/` with arm-specific
naming (`ws2lm_`/`ws2trie_`/`zhctc_`/`aedzh_` prefixes — no collisions
with the harness or Agent A/C caches); subset/smoke runs MUST pass
`--cache-tag` (trie runner) to avoid poisoning full-set caches. Every
runner is idempotent (cache-hit resume).

## Boundaries hit / honest limitations

1. **C3.4**: stored prob artifacts are censored (tie mass is a float32
   artifact of `sigmoid` saturation; logit(1.0) unrecoverable) — exact
   control requires wiring LOGITS at the harness level (parent decision;
   shared files untouched). Per-split exactness not claimable (marginal
   guarantee only). Cross-TTS drift (5× on EN p1) shows the exchangeability
   assumption is binding — paper language must carry it.
2. **C2.3**: gate-level analysis only (no decode) — promotion of the
   faithful variant deferred as NOT justified (measured, not assumed).
3. **C2.4 zh LM**: LM prior down-weights rare hotwords → the LM-weighted
   arm adds ~zero over no_gate at N=100 on zh (uniform weighting wins);
   b/u/overall CER keys are CER-named in the zh harness (rendering fixed).
4. **C2.4 zh CTC**: spotter is Common Voice-trained (read speech) vs
   TTS-inserted eval audio — domain gap documented via the sanity/control
   AUCs; the gate's zh strength partly reflects spotter strength (EN's
   960h spotter was much weaker) — stated for honesty.
5. **C2.2**: greedy decoding only (beam>1 needs bias-row replication);
   prefix constraint is suffix-based (a word's prefix generated inside a
   DIFFERENT word can trigger continuations — TurboBias has the same
   property); the decisive β=8/12 sweep is the mechanism proof (see
   results table).
6. **B1.2**: AED-L is the weaker zh base on this benchmark (backbone
   contrast, labelled); span-boost (dyn_vocab.py) remains CTC-base-only —
   AED gets the logits-fusion analog (documented scoping decision);
   `decode_max_len=128` caps generation (harness convention); the OOM
   incident (32GB accumulation at decode_max_len=0) is fixed + documented.
7. **General**: no shared harness file was edited while Agent A's wsd
   chain was in flight (all parity work in standalone runners); GPU
   discipline followed throughout (nvidia-smi + ps before each launch;
   the one >10GB footprint — AED at 32GB — was an accident fixed by the
   decode cap, and the OOM collision was with transient contention, not
   with Agent A/C jobs).

## Artifact index (server, gitignored)

- `outputs/experiments/conformal_threshold/{results.json,summary.md,summary.csv}`
- `outputs/experiments/ws2/ctc_firstpass/{results.json,summary.md,sweep.csv}`
- `outputs/experiments/ws2/zh_lm/{lm_build.json,select.json,e2e.json,summary.md,beta_curve.csv}`
- `outputs/experiments/ws2/zh_ctc/{cal.json,e2e.json,summary.md}`
- `outputs/experiments/ws2/lm_beta_en/{select.json,full.json,summary.md,beta_curve.csv}`
- `outputs/experiments/ws2/trie_boost/{results.json,summary.md}`
- `outputs/experiments/wsb_aed/{results.json,summary.md}`
- `models/wav2vec2-large-xlsr-53-chinese-zh-cn/`, `/data/apoman/models/FireRedASR-AED-L/`
- Logs: `logs/planrem_{conformal,ctc_firstpass,zh_lm,zh_lm_select,zh_lm_e2e,zh_ctc,zh_ctc_e2e,lm_beta,trie,aed_download,aed_zh}.log`

## Code index (local commits, no push)

- NEW `src/jepa_bias/eval/conformal_threshold.py` + tests (18) — C3.4
- NEW `src/jepa_bias/integration/trie_boost.py` + tests (8) — C2.2
- NEW `experiments/run_conformal_threshold.py` — C3.4 eval
- NEW `experiments/run_ctc_firstpass.py` — C2.3
- NEW `experiments/run_ws2_zh_lm.py` — C2.4 zh LM
- NEW `experiments/run_ws2_zh_ctc.py` — C2.4 zh CTC/DVPA
- NEW `experiments/run_ws2_lm_beta.py` — C2.1
- NEW `experiments/run_ws2_trie_boost.py` — C2.2
- NEW `experiments/afg_aed_smoke.py`, `experiments/run_wsb_aed_zh.py` — B1.2
- NEW `scripts/aed_download_resilient.sh` — B1.2 acquisition
- MODIFIED `src/jepa_bias/benchmarks/registry.py` — C2.5 (X-LANCE demotion,
  Le-2021 note fix, DVPA D1-D4 + B1.2 coordination note)
