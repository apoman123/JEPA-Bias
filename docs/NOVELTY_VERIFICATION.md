# NOVELTY VERIFICATION — JEPA-Bias calibrated false-accept control for contextual biasing

> **Date**: 2026-12-24 ・ **Purpose**: independent, skeptical verification of whether
> "calibrated P(hotword present) + target-FPR (false-accept) control + predictive
> verification gate for contextual/hotword biasing" is actually novel, or whether
> prior SOTA already does it. **Honesty over reassurance**: this document reports
> what the literature check found, including close prior art and caveats.
> **Epistemic status of the verdict**: "not found in public literature as of
> 2026-12-24" — see §7 (Limitations) for what "not found" can and cannot mean.
> **Method**: full-text PDF reads of ~14 primary papers + abstract/metadata
> verification of ~20 more + arXiv API query log (§9) + cross-check against
> `docs/RESEARCH_DIRECTION_SURVEY.md` and `docs/WS7_HOMOPHONE_STRESS_PLAN.md` (§8).
> CPU-only literature work; no GPU touched.

---

## 1. The claim under verification (decomposed)

JEPA-Bias claims three pillars, each of which was checked separately:

- **P-a. Calibrated P(hotword present)**: the gate outputs a *calibrated*
  probability that a candidate hotword is actually present in the audio
  (isotonic/Platt on a held-out split; ECE reported), not a raw score.
- **P-b. Target-FPR / false-accept control**: the gate is *deployed at a chosen
  false-accept operating point* (e.g., 1% FPR), i.e., the operating point is a
  first-class, settable quantity — and (strongest wording in repo docs) a
  "probabilistic guarantee" that the biasing literature lacks.
- **P-c. Predictive verification**: the score comes from a JEPA-style
  *conditional latent-prediction* mechanism ("if this hotword were really in the
  audio, could the model predict its latent representation from context?").

The negative claim bundled with these: **existing contextual-biasing gates —
including AFG-Bias's BCE-trained gate and heuristic CAR gates — are uncalibrated
and provide no false-accept probability / FPR guarantee.** (Training a BCE/sigmoid
gate does not imply calibration; calibration + a target-FPR operating point is
asserted as the differentiator.)

---

## 2. What was verified and how

| Evidence tier | Papers (full text read) | Papers (abstract/metadata verified) |
|---|---|---|
| Biasing gates | AFG-Bias (IS 2026), CBCB (IS 2024), Le 2021 deep biasing, Zhao 2019 shallow fusion, Harding 2023, PRISM (EMNLP 2023), X-LANCE/CTC-Assisted LLM (SLT 2024), UGPCB (IS 2026), CTC-WS (IS 2024), Kwok 2025 (IS 2025), TurboBias (arXiv 2508.07014), Huang & Wang (ASRU 2025), One Gate Two Channels (arXiv 2612.26099), OWSM-Biasing (IS 2025), GLCLAP+GRPO (arXiv 2512.21828) | Alexandridis 2023 gated adapters, Adaptive CATT (IS 2023), Context Bias Adaptive (Sci Rep 2025), VISH-ASR (arXiv 2610.27867), LOGIC (arXiv 2601.15397), DynVoc-production (ICASSP 2026), BR-ASR (IS 2025) |
| KWS / wake-word FA control | LLM-Synth4KWS (IS 2025, HTML full text) | Kumar 2020 wakeword verification, Samsung successive refinement (ICASSP 2023), MACR (IS 2026), MALEFA (arXiv 2604.03689) |
| Conformal / calibration / risk control for ASR & hallucination | Ernez 2023 (CPrima/PMLR v204), ICLR 2026 LTT-GER (body excerpt) | Conformal abstention (arXiv 2405.01563), multiple-testing hallucination detection (ACL Findings 2026), Guo 2017 (arXiv 1706.04599), LTT (arXiv 2110.01052) |
| JEPA / predictive verification | — | Audio-JEPA (arXiv 2507.02915), JELAR (arXiv 2609.34407), WavJEPA (arXiv 2509.23238), V-JEPA novelty scoring (arXiv 2608.01336), CHARM JEPA time-series (arXiv 2605.31580) |

arXiv API negative-result queries (Q1–Q9, §9) returned **no** paper combining
{conformal/calibration} × {hotword/biasing acceptance}, {JEPA} × {biasing/
hotword verification}, or {prediction residual} × {speech biasing}.

---

## 3. Novelty matrix

Legend: **✓** = present (verified in text) ・ **✗** = absent ・ **◐** = partial/
adjacent (see note) ・ "—" = not applicable. Verification tier: **F** = full text
read, **A** = abstract/metadata only.

### 3.1 Contextual-biasing / hotword-customization methods

| Method (venue, tier) | Gate / selection mechanism | (a) Calibrated P(present)? | (b) FPR / FA control? | (c) Target operating point? | (d) Predictive (JEPA-style) verification? |
|---|---|---|---|---|---|
| **AFG-Bias** (IS 2026 wu26i, F) | CAR sliding-window cosine + sigmoid Gate-MLP trained with **BCE** (Eq. 8, λg=0.2) + sparse mask | ✗ — BCE-trained sigmoid; no calibration analysis, no ECE, no reliability diagram | ✗ — hallucination suppression is structural (gate × mask); metrics are CER/Recall/F1 only | ✗ — fixed α=0.4, K=5, τ=3 | ✗ — attention fusion, not latent prediction |
| **CBCB** (IS 2024 yang24j, F) | Confidence-CV homophone detector; pinyin edit-distance threshold SIM_th=0.7; CV_th compared against whole-sentence CV | ✗ — heuristic thresholds on token-confidence dispersion | ✗ — precision reported; "slight increase in U-CER ... leading to false positives" acknowledged, uncontrolled | ✗ | ✗ |
| **Deep biasing / trie** (Le 2021, IS21, F) | Non-trainable trie → binary activation vector → joiner/NNLM injection | ✗ — no gate at all | ✗ — B-WER/U-WER; distractor-size sensitivity discussed, not controlled | ✗ | ✗ |
| **Shallow fusion** (Zhao 2019 zhao19d, F) | Contextual FST weight pushed into beam; **prefix-gated activation** for anti-context | ✗ | ✗ — anti-context degradation controlled by prefix heuristics + empty-prefix down-weighting (E6–E8), not by a rate | ✗ | ✗ |
| **TurboBias / GPU-PB** (arXiv 2508.07014, F) | GPU phrase-boosting tree, uniform-ish boosting weight | ✗ | ✗ — FA acknowledged: boosting weight manually reduced 1→0.7 "to avoid a large number of false accepts"; F-score 81.1→78.4 at 20K phrases | ✗ | ✗ |
| **Harding 2023 selective biasing** (IS 2023 harding23, F) | Slot-triggered biasing (model emits open/close tags); cites gated contextual adapters | ◐ — its ref [17] (Alexandridis et al., ICASSP 2023, A) is "trained to predict the **probability** of biasing being necessary for a particular frame" — a learned gate probability, but frame-level necessity toggle (compute-saving motive), **not** per-hotword presence, **not** calibrated, **no** FPR control | ✗ | ✗ | ✗ |
| **PRISM** (EMNLP 2023 Mittal et al., F) | TTS-speech-enriched KNN memory + trie; dynamic λ from min-distance; backoff beam score | ✗ — distance-based heuristic interpolation weight | ✗ — spurious matches prevented by word-level-match restriction + backoff accounting (heuristic) | ✗ | ✗ |
| **X-LANCE / CTC-Assisted LLM** (SLT 2024, arXiv 2411.06437, F) | Coarse CTC decode → 2-gram index → edit-distance filter → prompt injection | ✗ | ✗ | ✗ | ✗ |
| **OWSM-Biasing** (IS 2025 sudo25b, F) | Dynamic-vocabulary biasing on frozen OWSM; biasing weight μ | ✗ | ✗ | ✗ | ✗ |
| **UGPCB** (IS 2026 hou26, F) | Normalized-entropy gating (grid-searched τ∈{0.05..0.25}) + homophone bypass + Contrastive Homophone Penalty | ✗ — entropy heuristic | ◐ — FA **counts** reported (8→4 with gating; precision 99.38%; FA 11→33 at N=1000) but threshold is dev-grid-selected, no probability/rate control | ◐ — τ tuned on dev | ✗ |
| **CTC-WS** (IS 2024 andrusenko24, F) | CTC word-spotter log-prob vs thresholds (β_thr, γ_thr) | ✗ — spotter score | ◐ — "high false accept level" problem discussed (cloud→cuda); short words excluded from bias list; Hybrid training mitigates | ✗ | ✗ |
| **Kwok 2025 keyword-aware cost** (IS 2025 kwok25b, F) | TCPGen + ℓgen: P_igen explicitly trained as **binary classifier** of "token needs biasing" | ◐ — a presence-ish probability exists (P_igen), but **decision boundary fixed at 0.5**; no calibration (no ECE/reliability), scores not interpreted as calibrated P(present) | ◐ — **FAR/TAR computed and swept** (α: FAR 0.08→9.59, TAR 16.9→67.9) — closest biasing-side prior art to FA-rate reasoning | ✗ — no deployment-at-target-FAR; analysis only | ✗ |
| **Adaptive CATT** (IS 2023 xu23d, A) | Predictor-based streaming prediction of contextual-phrase occurrence (2-class detector) | ✗ — occurrence detection, uncalibrated | ✗ — over-biasing mitigation reported | ✗ | ✗ |
| **Context Bias Adaptive Model** (Sci Rep 2025 s41598-025-12121-4, A) | Bias Detector "dynamically assesses the presence of biased words"; activates bias layer conditionally | ✗ — presence assessment, uncalibrated | ✗ | ✗ | ✗ |
| **VISH-ASR** (arXiv 2610.27867, A) | Training-free Viterbi-guided CTC verification of hotwords before prompt injection | ✗ | ✗ — Best-F1 target/distractor separability metric; threshold-robustness ablation | ✗ | ✗ |
| **One Gate, Two Channels** (arXiv 2612.26099, Dec 2026, F) | Deficit-CTC acoustic gate a(w,u)>θ; decoupled prefix-support vs word-reward channels; Benefit/Harm budget framework | ✗ — **explicitly: "the band endpoints need no calibration"**; score-space cutoff | ✗ — dev-selected operating points at "matched development pass rates"; Benefit/Harm is an error-budget, not a probability | ◐ — operating-point discipline exists (dev-matched pass rates, frozen cutoffs) but no calibration/guarantee | ✗ |
| **LOGIC** (arXiv 2601.15397, A) | Logit-space context integration, explicit biasing strength | ✗ | ◐ — "average false alarm rate increase of 0.3%" reported as a metric | ✗ | ✗ |
| **DynVoc production** (ICASSP 2026, Microsoft, A) | Word-level FST dynamic vocabulary + robust training | ✗ | ◐ — problem explicitly acknowledged: "DynVoc tends to overbias and produce **high false-alarm rates** ... less reliable output entities"; mitigation = robust training, not calibration/rate control | ✗ | ✗ |
| **Neural biasing score** (Huang & Wang, ASRU 2025, arXiv 2510.23849, F) | Attention biasing-decoder per-token score → tol-threshold filter + shallow-fusion bonus | ✗ — discriminative score, tol heuristic | ✗ | ✗ | ✗ |
| **GLCLAP+GRPO** (arXiv 2512.21828, F) | Contrastive retrieval + GRPO RL; joint biased/context-free beam search | ✗ | ◐ — hallucination from distractors mitigated by RL reward + joint beam search; top-2 optimal (more candidates → more interference) | ✗ | ✗ |
| **JEPA-Bias (ours)** | JEPA-representation discriminative verification → isotonic calibration → target-FPR gate → plug-in injection on frozen ASR | **✓** — P(present) calibrated (isotonic; ECE reported; repo WS7: ECE 0.021–0.053 vs CAR 0.066–0.094) | **✓** — gate deployed at target FPR (1%); anti-FA measured at operating point | **✓** — deploy-at-target-FPR protocol (FPR 1%; target sweep 0.25%→10% in P4.4) | **✓◐** — JEPA-encoder-based verification; *conditional prediction residual* per se was weak in repo's own P4.2 ablation (sign-flipped AUC 0.24–0.32; disc-head carries the signal) — see §7.3 |

### 3.2 Adjacent literature that must be cited and differentiated

| Line | What exists (verified) | Why it is NOT the claimed contribution |
|---|---|---|
| **KWS / wake-word FA control** (Kumar 2020 A; Samsung 2023 A; MACR IS 2026 A; MALEFA A; LLM-Synth4KWS IS 2025 F) | False-alarm **operating points are standard** in keyword spotting: DET curves, FAR@fixed-FRR, "false alarms per hour" budgets (MACR: ≤0.5 FA/h), two-stage verification nets (Kumar 2020), FA-suppression losses (MALEFA: FAR 0.007%), confusable-group c-AUC + honest FAR<1% TTS-prior-shift reporting (LLM-Synth4KWS) | Task is *detection/triggering* of a fixed keyword, not *injection gating* for biasing an open transcript; operating points are **threshold-tuned on ROC/DET**, not calibrated probabilities, and carry no distribution-free guarantee. → "Deploy at a target FA rate" as an idea is **not novel to speech detection**; its application to biasing gates with calibrated probabilities is what appears new. |
| **Conformal / risk control for ASR** (Ernez 2023 CPrima F; ICLR 2026 LTT-GER F-excerpt) | Conformal Risk Control over wav2vec2.0 sentence sets (WER-controlled prediction sets); ICP for uncertain-word detection; LTT controlling expected relative WER degradation of adaptive N-best hypothesis selection in LLM-based ASR error correction | Risk is over **transcription quality / hypothesis sets**, not over **hotword presence/false acceptance**; nothing about biasing lists, injection gates, or per-candidate presence. → The statistical machinery is established in ASR-adjacent tasks; **applying calibrated presence-probability + target-FPR control to the biasing gate is not among them**. |
| **Conformal / FDR-controlled hallucination filtering (text LLMs)** (conformal abstention arXiv 2405.01563 A; multiple-testing detector ACL Findings 2026 A: "calibrated detection with controlled false alarm rate") | Distribution-free FA/FDR control of hallucination detection exists — in **text** LLM QA | Modality/task differ (text QA hallucination, not acoustic hotword presence in biasing); cited to show the "FPR-guaranteed hallucination filtering" concept is not invented here, and to position JEPA-Bias as its (apparently first) speech-biasing instance. |
| **ASR confidence calibration** (Guo 2017 A — canonical; "Identifying and Calibrating Overconfidence in Noisy Speech Recognition" arXiv 2509.07195 A; word-level confidence estimation lines A) | Token/transcript-level confidence calibration and overconfidence analysis for ASR exist | Calibrates *recognition confidence*, not *hotword presence for injection decisions*; no biasing gate, no target-FPR deployment. |
| **Predictive-residual / JEPA verification** (V-JEPA novelty scoring arXiv 2608.01336 A — "prediction-error novelty ... essentially an anomaly score", video driving; CHARM JEPA time-series anomaly detection A; Audio-JEPA A; JELAR arXiv 2609.34407 A) | Prediction-residual-as-anomaly-score is an established idea in vision/time-series; JELAR uses JEPA representations to suppress LALM hallucination via **training-time** latent-reasoning supervision | **No** work found using JEPA conditional latent prediction (or any predictive residual) as a *decoding-time verification gate for hotword injection in biasing*. JELAR is the closestJEPA-hallucination work but is training-time supervision of reasoning targets, not a calibrated presence gate. Audio-JEPA self-reports being *weakest* on keyword spotting — relevant honesty point for P-c (§7.3). |
| **"On-the-fly hotword adaptation" / "dynamic vocabulary activation"** | No paper with the exact name "on-the-fly hotword adaptation" was found (arXiv Q1). The functional space is covered by the dynamic-vocabulary/customization line: DynVoc (arXiv 2405.13344/2505.23077 A), OWSM-Biasing (F), DynVoc-production ICASSP 2026 (A), NIM4-ASR (arXiv 2604.18105 A) | None provides calibration or FA-rate control (DynVoc-production explicitly names high FA rates as an open problem). **Could not fully verify** whether a paper by the exact requested name exists — flagged, not fabricated. |

---

## 4. Closest-prior-art analysis (the four papers a reviewer would put against us)

1. **Kwok 2025 (IS 2025, kwok25b)** — the *only* biasing paper found that computes
   false-acceptance rates for a presence-style probability (P_igen). But: the
   decision boundary is fixed at 0.5 ("the FAR and TAR can be calculated by
   setting the decision boundary to 0.5"), there is no calibration step, no ECE,
   no reliability analysis, and no deployment-at-target-FAR — FAR/TAR is a
   diagnostic sweep over α, not an operating-point contract. **Differentiation
   is clean but must be explicit in the paper.**
2. **One Gate, Two Channels (arXiv 2612.26099, Dec 2026)** — the most recent
   gating-analysis work; shows the community is moving toward operating-point
   discipline (dev-matched pass rates, Benefit/Harm budgets, frozen cutoffs).
   It *explicitly disclaims calibration* ("the band endpoints need no
   calibration") for its score-space CTC deficit gate. Useful contrast:
   error-budget ≠ calibrated probability ≠ FPR guarantee. Postdates the repo
   survey (2026-12-22) — **add to survey**.
3. **Alexandridis et al. 2023 (Gated Contextual Adapters, ICASSP 2023)** —
   a *learned probability* in the biasing literature ("probability of biasing
   being necessary for a particular frame", per Harding 2023's description).
   Closest to "a biasing gate that outputs a probability" — but frame-level
   biasing-necessity toggling (compute-saving motive), uncalibrated, not
   per-hotword presence, no FPR control. **Must be cited** so the "first
   probabilistic gate" claim is not overstated.
4. **KWS FA-operating-point literature** (Kumar 2020; MACR; MALEFA;
   LLM-Synth4KWS) — target-FA operation is mature in wake-word detection.
   The paper should cite this line when claiming the operating-point
   contribution, and scope the claim to *biasing injection gating with
   calibrated probabilities*, not "first target-FA operating point in speech".

---

## 5. The gap JEPA-Bias fills (precise statement)

Based on everything verified above, the following statement is **supported by
the literature check** (as of 2026-12-24, public literature):

> Among contextual-biasing / hotword-customization methods (2019–2026,
> 20+ verified works spanning shallow fusion, deep biasing, trie/tree boosting,
> retrieval, Speech-LLM prompting, and the 2025–2026 gated wave), **none outputs
> a calibrated probability of hotword presence, and none controls or guarantees
> a false-accept rate at a declared operating point for the injection gate.**
> All gates are heuristic thresholds (entropy, CV, cosine, edit distance,
> spotter score), fixed hyperparameters (α, τ, K), dev-grid-selected values, or
> learned-but-uncalibrated classifiers (BCE gate, 2-class detectors, fixed-0.5
> P_igen). FA/false-alarm effects are *acknowledged* (TurboBias, CTC-WS,
> UGPCB, DynVoc-production, LOGIC, CBCB) and sometimes *counted* (UGPCB FA
> counts, Kwok25 FAR/TAR, LOGIC FA%), but never converted into a calibrated
> probability with a settable target-FPR contract.

The adjacent fields each hold one ingredient but not the combination:
KWS holds target-FA operating points (threshold-tuned, detection task);
conformal/risk-control holds distribution-free guarantees (applied to
transcription WER / hypothesis sets / text hallucination, not biasing);
JEPA holds predictive representations and residual-novelty scoring (vision/
time-series anomaly detection; JELAR training-time hallucination suppression),
but no decoding-time calibrated presence gate for biasing.

---

## 6. Verdict

**Verdict: NOVEL as a combination and as an application to contextual biasing —
with partial prior art on each individual ingredient. Defensible for ACL if
framed precisely and differentiated against the four closest works (§4).**

Decomposed:

| Pillar | Verdict | Reasoning |
|---|---|---|
| **P-a. Calibrated P(hotword present) for biasing** | **Novel** | No biasing work found that calibrates a presence score (no ECE/reliability anywhere in the surveyed gate literature). Closest: Kwok25 (uncalibrated P_igen at 0.5), Alexandridis23 (uncalibrated frame-level necessity probability). Confidence-calibration and conformal literature exists but targets transcription confidence / WER risk / text hallucination — not biasing acceptance. |
| **P-b. Target-FPR control / operating point for biasing injection** | **Novel for biasing; ingredient NOT novel to speech detection** | Target-FA operation is standard in KWS/wake-word (DET/FA-per-hour budgets) — must cite. Within biasing: operating-point *discipline* appears only in One Gate Two Channels (dev-matched pass rates, explicitly "no calibration") and Kwok25's FAR/TAR sweep. A settable, calibrated FPR contract for the injection gate: not found. |
| **P-c. JEPA-style predictive verification for biasing** | **Novel mechanism-application; framing caveat** | Prediction-residual anomaly scoring exists in vision/time-series; JELAR uses JEPA for hallucination suppression at training time. No decoding-time JEPA-predictive presence gate for biasing found. **However**: the repo's own P4.2 ablation found the conditional-residual signal weak/sign-flipped (AUC 0.24–0.32 raw; disc-head carries precision at 0.98+). The defensible claim is "calibrated verification gate on JEPA representations", with the residual mechanism presented as design motivation + ablated component — not as the empirically active signal. Overclaiming P-c would be falsified by our own ablations. |
| **Negative claim (existing gates uncalibrated, no FA guarantee)** | **Supported** | Verified per-method in §3.1 for every surveyed gate, including AFG-Bias (BCE, λg=0.2, no calibration analysis) — the repo survey's G1 claim stands and is extended (§8). |

**Required framing constraints for the paper** (novelty is only defensible with
these):
1. Cite + differentiate Kwok 2025, Alexandridis 2023 (gated adapters), One Gate
   Two Channels (2612.26099), and the KWS FA-operating-point line.
2. Scope "target-FPR control" to *biasing injection gating*; do not claim
   invention of FA-rate operating points in speech detection.
3. Say "calibrated empirical false-accept control", **not** "probabilistic
   guarantee", unless the threshold is selected by a distribution-free
   procedure (LTT/CRC-style, exchangeability assumed) — see §7.2.
4. Frame P-c per §7.3 (discriminative head on JEPA representations; residual
   ablated).

---

## 7. Honest caveats

### 7.1 Search limitations (what "not found" can mean)
- The general web-search tool hit its per-turn rate cap mid-survey; the
  remainder was done via arXiv API + direct PDF fetches (query log §9).
  Coverage of Interspeech 2026 / ICASSP 2026 / SLT 2024 proceedings is good but
  **not exhaustive**; some 2026 entries were verified at abstract level only
  (marked A in §3).
- Several 2026 arXiv IDs (26xx.xxxxx) come from search-engine results and could
  not each be individually re-verified beyond the snippet level (the repo
  survey carries the same flag).
- **Non-public industrial practice is invisible**: production biasing systems at
  Google/Meta/Amazon/Apple may internally use calibrated gating or FA budgets
  without publication. The verdict covers public literature only.
- "On-the-fly hotword adaptation" and "dynamic vocabulary activation" as
  *named* papers could not be pinned to exact titles (functional coverage in
  §3.2); flagged rather than fabricated.

### 7.2 The word "guarantee"
Isotonic/Platt calibration on a held-out split yields **empirical calibration**
(low ECE) and an empirically-controlled FA rate at the chosen threshold. A
*guarantee* (finite-sample, distribution-free) additionally requires a
conformal-style threshold selection (e.g., Learn-then-Test / Conformal Risk
Control, Angelopoulos et al. arXiv 2110.01052; Guo et al. arXiv 1706.04599 for
the calibration baseline) under an exchangeability assumption. Repo docs
currently say "probabilistic guarantee" in places (README, proposal P3/H3).
**Recommendation**: either (a) add an LTT/CRC threshold-selection step — the
ICLR 2026 LTT-GER paper shows the machinery is already being applied to ASR-
adjacent tasks, so a reviewer will ask why not here — or (b) soften to
"calibrated empirical FA control". Also note WS7's own finding: at N=1000 score
saturation creates tie mass (1.33%) exceeding the 1% target → the threshold
cannot always hit the target exactly (rank-rule overshoot reported honestly in
P4.4). The paper should carry this as a stated limitation of exact-FPR hitting.

### 7.3 Internal tension: P-c vs the repo's own P4.2 ablation
`docs/V2_PRECISION_PLAN.md` P4.2: the Mode-A conditional-residual score is weak
and sign-flipped (cached AUC 0.24–0.32 → negated 0.68–0.76), while the
**discriminative head on JEPA representations** carries the precision signal
(AUC 0.981–0.992). Audio-JEPA itself self-reports weakness on fine-grained
speech tasks (keyword spotting). Consequence for novelty: the *JEPA-predictive*
pillar is a design-motivation + representation choice, not (per our own data)
the active discriminative mechanism. The literature verdict on P-c ("no prior
JEPA-predictive biasing gate found") stands, but the paper's framing must not
imply the residual is doing the work unless future ablations show otherwise.

### 7.4 What would change the verdict
A published (or arXiv-public) 2025–2026 biasing paper that (i) calibrates a
hotword-presence score with held-out ECE/reliability, (ii) selects the gate
threshold from a target FPR, and (iii) reports deployment at that operating
point — would collapse P-a/P-b to "not novel". None was found in the queries
logged in §9. Given the field's velocity (One Gate Two Channels appeared Dec
2026), **re-run this check right before camera-ready**.

---

## 8. Cross-check against the repo's existing surveys

- **`docs/RESEARCH_DIRECTION_SURVEY.md` §2 G1** ("當今所有 gating/驗證機制全是
  heuristics … 沒有一個是校準的、給出 false-accept 概率控制的"; and the note that
  "Kwok 2025 显式做 FAR/TAR 但仍是分類邊界（0.5），非概率校準"): **CONFIRMED** by
  this independent check for every method surveyed (§3.1). No contradictions
  found.
- **Extensions the survey should absorb** (found here, not in the survey):
  1. **One Gate, Two Channels** (arXiv 2612.26099, Dec 2026) — recent gating
     analysis with explicit operating-point discipline and an explicit
     "no calibration" stance; strongest current contrast for our claim.
  2. **KWS/wake-word FA-operating-point line** (Kumar 2020, Samsung 2023, MACR
     IS 2026, MALEFA, LLM-Synth4KWS c-AUC/FAR<1%) — adjacent prior art that
     must be cited when claiming operating-point novelty.
  3. **Conformal/risk-control-for-ASR line** (Ernez 2023 CPrima; ICLR 2026
     LTT-GER) and **text-LLM conformal hallucination detection** (conformal
     abstention; ACL F 2026 multiple-testing with controlled FA rate) — the
     statistical machinery our "guarantee" wording borrows from; closest
     methodological neighbors.
  4. **Alexandridis et al. 2023 gated contextual adapters** — a learned
     "probability of biasing being necessary" already exists in the biasing
     literature (frame-level, uncalibrated); the survey lists Harding 2023 only
     as "selective 規則".
  5. **DynVoc-production (ICASSP 2026)** explicitly names high false-alarm
     rates as a production problem — good citation for "the field acknowledges
     FA but has no rate control".
- **`docs/WS7_HOMOPHONE_STRESS_PLAN.md` gap claim** ("沒有任何 prior work 在全同音
  distractor 集下报告校準的 false-accept 概率"; BR-ASR/PARCO/CBCB/UGPCB treat
  homophones as hard-negatives/detection/penalty, never calibrated probability):
  **CONFIRMED and can be strengthened** — the check found no biasing work
  reporting calibrated FA probability under *any* distractor set (homophone or
  random), and no biasing work with conformal/guarantee-style FA control at
  all. The WS7 framing ("no calibrated FA under all-homophone set") is
  therefore a strict subset of a broader true gap; the paper may state the
  broader gap and keep the homophone set as the hardest instance of it.
- WS7 internal measurements (EN: jepa_utt ECE(iso) 0.0449, TPR@FPR1% 0.7468 vs
  car_utt ECE 0.0943, AUC 0.59) are consistent with the calibrated-vs-
  uncalibrated contrast the novelty claim needs — but they are experimental
  evidence, not novelty evidence; keep them out of the novelty argument.

---

## 9. Search log (reproducibility)

**Web searches** (general engine; hit per-turn cap after ~45 queries — the
cap event itself is logged here for honesty): AFG-Bias IS2026; CBCB IS2024;
Le 2021 deep biasing; conformal prediction ASR; PRISM EMNLP 2023; X-LANCE;
OWSM-Biasing; TurboBias; Zhao 2019 shallow fusion; Harding 2023; conformal
hallucination FDR; JEPA audio verification; on-the-fly hotword adaptation;
Whisper hallucination detection; calibrated biasing gate; keyword spotting
conformal FA; ASR confidence calibration; selective prediction ASR risk
control; CTC-assisted LLM SLT 2024; Alexandridis gated contextual adapters;
JELAR; Kwok 2025 FAR/TAR; LLM-Synth4KWS; One Gate Two Channels; wake-up false
alarm successive refinement; contextual biasing + conformal; JEPA + hotword;
KeyASRBench; Adaptive CATT; TurboBias 20K FA; Production-scale DynVoc;
ASRU 2025 neural biasing score; VISH-ASR; Context Bias Adaptive Model;
LTT/risk-control speech; confidence × hotword. Access date 2026-12-24.

**arXiv API queries** (export.arxiv.org, 2026-12-24; Q1–Q9 as run):
- Q1 `all:"hotword" AND all:"adaptation" AND cat:eess.AS` → no exact-name match
  (nearest: NIM4-ASR arXiv 2604.18105).
- Q2 `abs:"conformal" AND (abs:"hotword" OR abs:"keyword spotting" OR abs:"wake word")` → no conformal×KWS/hotword paper.
- Q3 `abs:"JEPA" AND (abs:"biasing" OR abs:"hotword" OR abs:"keyword" OR abs:"hallucination")` → only JELAR (2609.34407) + unrelated JEPA domains.
- Q4 `abs:"false accept" AND (abs:"biasing" OR abs:"hotword")` → nothing on biasing FA control.
- Q5 `abs:"conformal prediction" AND abs:"speech recognition"` → empty (Ernez 2023 is PMLR, not arXiv-indexed under this phrasing — found via web search instead).
- Q6 `abs:"calibration" AND abs:"hallucination" AND cat:eess.AS` → no biasing/hotword calibration paper.
- Q7 `abs:"confidence" AND abs:"hotword"` → empty.
- Q8 `abs:"prediction residual" AND (cat:eess.AS OR cat:cs.CL)` → nothing relevant to biasing verification.
- Q9 `abs:"false alarm" AND abs:"biasing"` → LOGIC (2601.15397) only.
- Metadata confirmations: arXiv 1706.04599 (Guo et al. 2017), 2110.01052
  (Angelopoulos et al., LTT), 2306.00804 (Adaptive CATT), 2506.09448
  (OWSM-Biasing), 2601.15397 (LOGIC), 2604.03689 (MALEFA), 2405.01563
  (conformal abstention).

**Direct PDF/HTML fetches read in full** (cached under
`~/.hermes/profiles/jarvis/cache/scratch/novelty_pdfs/`): ISCA archive PDFs for
wu26i (AFG-Bias), hou26 (UGPCB), harding23, yang24j (CBCB), andrusenko24
(CTC-WS), kwok25b, sudo25b (OWSM-Biasing), le21; arXiv HTML/PDF for 2508.07014
(TurboBias), 2510.23849, 2612.26099, 2411.06437, 2512.21828, 2505.22995
(LLM-Synth4KWS); PMLR v204 ernez23a; ICLR 2026 LTT-GER proceedings excerpt.

---

## 10. Verified citation list

All entries below were located via the queries above; tier **F** = full text
read, **A** = abstract/metadata verified. No citation in this document is
unverified; where verification was partial it is marked.

1. L. Wu, L. Zhao, Y. Zheng, H. Fei, Q. Yang. "AFG-Bias: Acoustic-Fusion-Gated
   Biasing for Plug-and-Play Hotword Customization in LLM-Based ASR."
   *Interspeech 2026*, pp. 4608–4612. DOI 10.21437/Interspeech.2026-2029. (F)
2. C. Yang, L. Zheng, S. Tian, G. Cheng, S. Xiao, T. Li. "Contextual Biasing
   with Confidence-based Homophone Detector for Mandarin End-to-End Speech
   Recognition." *Interspeech 2024*, pp. 748–752 (ISCA yang24j). (F)
3. D. Le, M. Jain, G. Keren, S. Kim, et al. "Contextualized Streaming
   End-to-End Speech Recognition with Trie-Based Deep Biasing and Shallow
   Fusion." *Interspeech 2021* (IS21); arXiv:2104.02194. (F)
4. D. Zhao, T. N. Sainath, D. Rybach, P. Rondon, D. Bhatia, B. Li, R. Pang.
   "Shallow-Fusion End-to-End Contextual Biasing." *Interspeech 2019*,
   pp. 1418–1422. DOI 10.21437/Interspeech.2019-1209. (F)
5. P. Harding, S. Tong, S. Wiesler. "Selective Biasing with Trie-based
   Contextual Adapters for Personalised Speech Recognition using Neural
   Transducers." *Interspeech 2023* (harding23). (F)
6. A. Alexandridis, K. Mysore Sathyendra, G. P. Strimel, F.-J. Chang,
   A. Rastrow, N. Susanj, A. Mouchtaris. "Gated Contextual Adapters for
   Selective Contextual Biasing in Neural Transducers." *ICASSP 2023*.
   IEEE doc 10095322. (A)
7. A. Mittal, S. Sarawagi, P. Jyothi, G. Saon, G. Kurata. "Speech-enriched
   Memory for Inference-time Adaptation of ASR Models to Word Dictionaries"
   (PRISM). *EMNLP 2023*, pp. 14820–14835. (F)
8. G. Yang, Z. Ma, Z. Gao, S. Zhang, X. Chen. "CTC-Assisted LLM-Based
   Contextual ASR." *IEEE SLT 2024*, pp. 126–131; arXiv:2411.06437
   (SJTU X-LANCE lab). (F)
9. Y. Sudo, Y. Fujita, A. Kojima, T. Mizumoto, et al. "OWSM-Biasing:
   Contextualizing Open Whisper-Style Speech Models for Automatic Speech
   Recognition with Dynamic Vocabulary." *Interspeech 2025* (sudo25b);
   arXiv:2506.09448. (F)
10. Y.-J. Hou, Y.-F. Shao, W.-Q. Zhang. "UGPCB: Uncertainty-Gated Phonetic
    Contextual Biasing for Improving Hotword Recognition in Large Speech
    Models." *Interspeech 2026*, pp. 3106–3110.
    DOI 10.21437/Interspeech.2026-1577. (F)
11. A. Andrusenko, A. Laptev, V. Bataev, V. Lavrukhin, B. Ginsburg. "Fast
    Context-Biasing for CTC and Transducer ASR Models with CTC-based Word
    Spotter." *Interspeech 2024*, pp. 757–761 (andrusenko24). (F)
12. C. Y. Kwok et al. "Improving Synthetic Data Training for Contextual
    Biasing Models with a Keyword-Aware Cost Function." *Interspeech 2025*
    (kwok25b), pp. 3888–3892. (F — FAR/TAR §2.3 + Table 3 read)
13. "TurboBias: Universal ASR Context-Biasing powered by GPU-accelerated
    Phrase-Boosting Tree." arXiv:2508.07014. (F)
14. P. Harding et al. context above; S. Tong, P. Harding, S. Wiesler.
    "Slot-triggered Contextual Biasing for Personalized Speech Recognition
    using Neural Transducers." *ICASSP 2023* (cited within [5]). (A)
15. T. Xu, Z. Yang, K. Huang, P. Guo, et al. "Adaptive Contextual Biasing for
    Transducer Based Streaming Speech Recognition." *Interspeech 2023*
    (xu23d); arXiv:2306.00804. (A/metadata F)
16. "Adaptive context biasing in transformer-based ASR systems" (Context Bias
    Adaptive Model). *Scientific Reports* (2025), s41598-025-12121-4. (A)
17. "VISH-ASR: Viterbi-Guided Selection of Hotwords for Speech-LLM Contextual
    ASR." arXiv:2610.27867. (A)
18. Y. Zheng, A. Zhu, M. Chen, Y. Jiang. "One Gate, Two Channels: Separating
    Prefix Support from Word Rewards in Acoustic Hotword Filtering."
    arXiv:2612.26099 (Dec 2026). (F)
19. "LOGIC: Efficient and Robust Contextual Biasing for Speech LLMs via
    Logit-Space Integration." arXiv:2601.15397. (A)
20. J. E. García Lainez, T. Sun, S. Ling, Y. Gong, H. Wang. "Production-Scale
    Dynamic Vocabulary ASR Biasing with Word-Level FST and Robust Training."
    *ICASSP 2026*, pp. 16617–16621. DOI 10.1109/icassp55912.2026.11463267. (A)
21. W. Huang, W. Wang. "A Neural Model for Contextual Biasing Score Learning
    and Filtering." *ASRU 2025*; arXiv:2510.23849. (F)
22. Y. Kong, J. Hou, J. Tang, et al. "Contextual Biasing for LLM-Based ASR
    with Hotword Retrieval and Reinforcement Learning" (GLCLAP+GRPO).
    arXiv:2512.21828. (F)
23. X. Gong et al. "BR-ASR: Efficient and Scalable Bias Retrieval Framework
    for Contextual Biasing ASR in Speech LLM." *Interspeech 2025* (gong25);
    arXiv:2505.19179 (per [1] refs). (A — via AFG-Bias reference list + repo survey)
24. A. Kumar. "Building a Robust Word-Level Wakeword Verification Network."
    *Interspeech 2020* (kumar20c). (A/excerpt F)
25. "To Wake-up or Not to Wake-up: Reducing Keyword False Alarm by Successive
    Refinement." *ICASSP 2023*; arXiv:2304.03416 (Samsung). (A)
26. H. Zhang, G. Zhu, Z. Qin. "Margin-Aware Contrastive Regularization for
    Robust Streaming Keyword Spotting under Strict False-Alarm Constraints"
    (MACR). *Interspeech 2026* (zhang26ha). (A)
27. "MALEFA: Multi-granularity Learning and Effective False Alarm Suppression
    for Zero-shot Keyword Spotting." arXiv:2604.03689. (A)
28. "LLM-Synth4KWS: Scalable Automatic Generation and Synthesis of Confusable
    Data for Custom Keyword Spotting." *Interspeech 2025* (zhu25b),
    pp. 2675–2679. DOI 10.21437/Interspeech.2025-1005; arXiv:2505.22995. (F)
29. F. Ernez, A. Arnold, A. Galametz, C. Kobus, N. Ould-Amer. "Applying the
    conformal prediction paradigm for the uncertainty quantification of an
    end-to-end automatic speech recognition model (wav2vec 2.0)."
    *CPrima 2023*, PMLR v204. (F)
30. "Confident and Adaptive Generative Speech Recognition via Risk Control."
    *ICLR 2026* (LTT-based adaptive hypothesis selection for LLM ASR error
    correction). (F-excerpt)
31. "Mitigating LLM Hallucinations via Conformal Abstention." arXiv:2405.01563. (A)
32. "Principled Detection of Hallucinations in Large Language Models via
    Multiple Testing." *Findings of ACL 2026*, 2026.findings-acl.1705. (A)
33. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. "On Calibration of Modern
    Neural Networks." *ICML 2017*; arXiv:1706.04599. (A/metadata F)
34. A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, et al. "Learn
    then Test: Calibrating Predictive Algorithms to Achieve Risk Control."
    arXiv:2110.01052. (A/metadata F)
35. "Audio-JEPA: Joint-Embedding Predictive Architecture for Audio
    Representation Learning." arXiv:2507.02915 (ICME 2025). (A)
36. "Beyond Textual Chain-of-Thought: JEPA-Conditioned Latent Reasoning for
    Large Audio Language Models" (JELAR). arXiv:2609.34407. (A)
37. "WavJEPA: Semantic learning unlocks robust audio foundation models for
    raw waveforms." arXiv:2509.23238. (A)
38. "Asleep at the Wheel: JEPA's Limitations in Evaluating Novel Driving
    Data" (V-JEPA prediction-error novelty scoring). arXiv:2608.01336. (A/excerpt F)
39. "Giving Sensors a Voice: Multimodal JEPA for Semantic Time-Series
    Embeddings" (CHARM). arXiv:2605.31580. (A/excerpt)
40. "Identifying and Calibrating Overconfidence in Noisy Speech Recognition"
    (Whisper). arXiv:2509.07195. (A)
41. X. Shi, Y. Yang, Z. Li, et al. "SeACo-Paraformer: A Non-Autoregressive
    ASR System with Flexible and Effective Hotword Customization Ability."
    *ICASSP 2024*, pp. 10346–10350 (per [1] refs). (A)
42. "KeyASRBench: Measuring Whole-Phrase Keyword Preservation in Real-World
    ASR." arXiv:2611.10852. (A — repo proposal already cites; verified exists)

---

*Prepared as a subagent literature-verification task; CPU-only, no GPU
touched (GPU1 AFG-Bias zh baseline undisturbed). Verdict summary for the
parent agent: **novel as combination/application; ingredients have adjacent
prior art; four must-cite differentiations (Kwok 2025, Alexandridis 2023,
One Gate Two Channels, KWS FA-operating-point line); 'guarantee' wording
needs LTT/CRC backing or softening; P-c framing must match the repo's own
P4.2 ablation (disc-head carries the signal, residual weak).*
