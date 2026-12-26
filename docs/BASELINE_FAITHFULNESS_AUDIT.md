# Baseline Faithfulness Audit — JEPA-Bias v2.0 SOTA Comparisons

> **Date**: 2026-12-24 ・ **Scope**: research + code review only (no GPU/training runs)
> **Trigger**: `experiments/car_baseline.py` was found to be a simplified hand-crafted
> proxy that is explicitly NOT the faithful AFG-Bias (its own docstring admits this).
> Question audited: **are the OTHER baselines in our comparisons also strawmen?**
> **Method**: (1) inventory what is actually implemented + RUN vs merely catalogued;
> (2) line-level comparison of each run arm against its ORIGINAL paper (sources
> verified on ISCA Archive / ACL Anthology / arXiv — links in §6); (3) plausibility
> cross-check of our reported numbers; (4) fair-comparison (dataset/protocol/backbone)
> assessment. Honesty rule applied throughout: a strawman is called a strawman; a
> genuinely weak baseline is called genuinely weak — they have different implications.

---

## 0. TL;DR verdict table

| Arm / baseline | Run where | Original method (verified source) | Verdict | Safe paper claim? |
|---|---|---|---|---|
| `lm_shallow_fusion` | EN (WS2 S2.1, N=0–2000 ×3 seeds) | Shallow-fusion / decoding-side boosting family (Zhao 2019 zhao19d; NGPU-LM/KMP/TurboBias/Harding23 lineage) | **PARTIAL** — right foil (ungated boosting), wrong variant + under-tuned operating point | "beats ungated LM-weighted hotword boosting" ✅; "beats LM shallow fusion (Zhao19/TurboBias)" ❌ |
| `ctc_ws_gate` | EN (WS2 S2.1) | CTC-WS (Andrusenko et al., Interspeech 2024, arXiv:2406.07096, NeMo) | **PARTIAL** — mechanism verified sound; it is a CTC *alignment-score gate*, NOT the paper's context-graph spotter + greedy-comparison biasing method | "off-the-shelf CTC spotter scores are a weak gate here" ✅; "CTC-WS (Andrusenko24) is weak here" ❌ |
| `car_word_gate` / `car_utt_gate` | EN + zh (v2 core, WS3) | AFG-Bias CAR (Wu et al., Interspeech 2026, wu26i) | **STRAWMAN as an AFG-Bias representative** (confirmed; docstring-honest) | "beats a hand-crafted CAR-style heuristic gate" ✅; "beats AFG-Bias" ❌ |
| `occurrence_ker` | EN (S2.3 table column) | Metric (KeyASRBench-style), NOT a baseline | **OK** — implemented, count-aware; ≡ recall on v2 data (honest note exists) | n/a (metric) |
| CBCB (yang24j) | **not run** | Yang et al., Interspeech 2024 | catalogued only (registry Tier-2) | no claim possible (nothing run) |
| Trie deep biasing + SF (le21) | **not run** | Le et al., Interspeech 2021 (Meta) | catalogued only | no claim possible |
| Dyn Vocab (動態詞表激活) | arm WIRED (dvpa_conf_gate, EN); GPU run pending | attribution VERIFIED 2026-12-26 (see §2.5): Lin et al., Proc. Interspeech 2025 (lin25g) | §2.3 activation-rule adaptation (docs/DVPA_ARM_NOTES.md) | scoped claim only; paper numbers NOT comparable |
| PRISM | **not run** | Mittal et al., EMNLP 2023 | catalogued only | no claim possible |
| X-LANCE (CTC-Assisted LLM) | **not run** | registry lists it Tier-1 "rerun" | **registry Tier-1 promise unfulfilled** — either implement or demote | — |
| `no_gate` / `always_boost` | EN + zh | harness controls (not SOTA) | OK as controls — but see §3.3 magnitude-mismatch note | — |

**Bottom line**: the *harness protocol* (same bias lists / seeds / anti-context /
injection path / metrics) is genuinely apples-to-apples and is NOT the problem. The
problem is **arm labeling + operating points**: two of the three "SOTA" arms are
faithful-in-mechanism but mislabeled relative to their papers, one (CAR) is a known
strawman, and the LM arm's failure numbers are partly artifacts of an under-tuned,
magnitude-mismatched configuration. No arm needs its *numbers* thrown away; each
needs its *claim scope* fixed, and two need re-tuning/re-implementation to support
stronger claims.

---

## 1. Inventory — what is implemented + RUN vs catalogued

### 1.1 Actually implemented AND run

| Arm | Implementation | Runs |
|---|---|---|
| `no_gate`, `always_boost` | `run_v2_core.py` (harness controls) | EN v2 core N∈{0,100,500,1000,2000} ×3 seeds; zh (run_v2_zh) N∈{0,100} ×3 |
| `car_word_gate`, `car_utt_gate` | `run_v2_core.py` + `car_baseline.py` (hand-crafted mel-coverage CAR proxy) | EN v2 core (all N); zh WS3 (all N) |
| `jepa_word_gate`, `jepa_utt_gate` | `run_v2_core.py` (proposed method) | EN v2 core (all N); zh WS3 |
| `lm_shallow_fusion` | `ws2_arms.py` + `run_ws2_sota.py` (stage `lm`/`beta`/`s21`) | **EN only** — WS2 S2.1, N∈{0,100,500,1000,2000} ×3 seeds (`outputs/experiments/ws2/`) |
| `ctc_ws_gate` | `ws2_arms.py` + `run_ws2_sota.py` (stage `ctccal`/`s21`); spotter = `wav2vec2-base-960h` | **EN only** — same sweep |

### 1.2 Catalogued only (registry `Tier-2 = reimplement`, nothing implemented, nothing run)

Confirmed by grep across `experiments/`, `src/`, `scripts/`: the only hits for
CBCB / Trie / Dyn-Vocab / PRISM are the `registry.py` entries, the profile-name
list in `tests/unit/test_conditions.py`, and the WS5 conditions-ledger profile
definitions (`ws5_conditions_alignment.json` lists `cbcb`/`dyn_vocab` profiles with
violations — profiles *defined*, runs *absent*). No output artifact contains any of
these arms.

- **AFG-Bias** (Tier-2): only the simplified CAR proxy exists (`car_baseline.py`,
  self-labeled "NOT the AFG-Bias model"). The real AFG-Bias = trained cross-modal
  retrieval space + BCE-trained fusion gate — neither reproduced.
- **CBCB** (Tier-2, yang24j IS 2024): catalogued, not implemented.
- **Trie deep biasing + SF** (Tier-2, le21 IS 2021): catalogued, not implemented.
- **Dyn Vocab / 動態詞表激活** (Tier-2, Lin et al., Proc. Interspeech 2025 —
  attribution VERIFIED 2026-12-26, see §2.5): arm `dvpa_conf_gate` WIRED on the
  unified harness (EN track); GPU run pending.
  Note: `src/jepa_bias/integration/dyn_vocab.py` hosts JEPA-Bias's OWN CTC
  span-boost integration path (§4.3 path b, unchanged) AND — since 2026-12-26 —
  the DVPA §2.3 confidence-activation mechanism (`dvpa_*` functions) for the
  baseline arm; it is still NOT a full Dyn-Vocab reproduction (the trained
  bias module §2.1-2.2 is out of scope under the frozen-backbone clause).
- **PRISM** (Tier-2, EMNLP 2023): catalogued, not implemented.
- **X-LANCE** (registry **Tier-1 "rerun"**): catalogued, not implemented, not run —
  a Tier-1 strategy promise that is unfulfilled. Demote to Tier-2/3 or implement.
- **Base models** Parakeet-CTC-0.6b / FireRedASR (registry Tier-1): not run.
  Whisper-large-v3 is the harness base (that IS run, as `no_gate`).
- **Tier-3 set** (NAM+, BR-ASR, UGPCB, EHRA, …): cite-only by design, correctly
  isolated in `docs/WS2_TIER3_CITATIONS.md` with ⚠ comparability caveats. No issue.

### 1.3 `occurrence_ker` — metric, not a baseline

Implemented in `src/jepa_bias/eval/e2e_eval.py::occurrence_ker` (count-aware,
casefold, KeyASRBench convention `1 − lost/total`), run in the S2.3 suite as the
occ-KER column. The repo's honest note is correct and should be kept: v2.0 data has
exactly one hotword occurrence per item, so KER ≡ recall numerically on this
benchmark (dataset property, not a bug); count-aware logic only differentiates on
multi-occurrence data (WS7 homophone sets).

**Key structural finding**: the "multi-SOTA comparison" (S2.1) currently consists of
{ungated LM-boosting proxy, CTC-score gate proxy, hand-crafted CAR proxy} + controls.
The bilingual (zh) comparison consists of {CAR proxy + controls} only — the two WS2
Tier-1 arms were never run on AISHELL-1 (`run_v2_zh.py` imports the six v2 `ARMS`;
no ws2 arms). Any "multi-SOTA, bilingual" claim in the paper is currently
over-scoped on both axes.

---

## 2. Per-baseline audit

### 2.1 `lm_shallow_fusion` — verdict: **PARTIAL** (honest foil, under-tuned + mislabeled variant)

**Original method(s).** The name conflates a family:
- *Shallow fusion* for contextual biasing: Zhao et al., Interspeech 2019 (zhao19d,
  "Shallow-Fusion End-to-End Contextual Biasing", arXiv:1906.09292) — bias phrases
  as n-gram WFSTs composed into **beam-search decoding**, adding the bias-LM log-prob
  of the phrase *in hypothesis context* to beam scores.
- *Decoding-side boosting* (the family the repo docstring actually names):
  NGPU-LM / KMP / TurboBias (arXiv:2508.07014, NeMo) / Harding 2023 — GPU-accelerated
  or **prefix-trie-constrained** boosting, specifically designed to *prevent*
  over-biasing (TurboBias reports F-score 81→78 only at 20K words; Harding23
  "practically eliminate over-biasing" per our own survey).

**What we implemented** (`ws2_arms.py` + `whisper_asr.py::build_bias_matrix`):
char n-gram LM (orders 1–4, Jelinek–Mercer, add-α) on LibriSpeech train-clean-100
(28.5k texts) → per-word mean log2-prob → per-list relative weight
`P(w)/max P(w)` (floor 0.05) → **static** per-token logits boost
`β × weight(word)` on every subword id of every listed word at **every** decoding
step, greedy decoding, no gate. β=8.0 grid-selected.

**Deviations from the originals (specific):**
1. **No in-decoding LM scoring.** The LM only *weights a static boost magnitude*;
   it never scores hypotheses during decoding. Zhao19-style shallow fusion and
   KMP-style fusion are decoding-time score fusion. Ours is "LM-prior-weighted
   hotword logit boosting" — a real baseline in the literature, but not shallow fusion.
2. **No prefix constraint.** Harding23/TurboBias constrain boosting to hypotheses
   whose *prefix matches* the bias phrase — the exact mechanism that suppresses the
   over-biasing/false-accept failure mode. Ours boosts unconditionally at all steps,
   so it exhibits precisely the failure mode the cited strong methods were built to
   fix (observed: anti_FA 0.01→0.023→0.05 at N=500→1000→2000; B-WER
   0.35→1.0→1.5→2.67).
3. **Under-tuned operating point.** β=8.0 was selected **at the grid boundary**
   (`lm_beta.json`: grid {1,2,4,8}, F1 0.133/0.167/0.167/0.336 — still rising), and
   the selection criterion (F1 − anti_FA) was evaluated on a tiny subset
   (30 pos / 15 anti, n_bias=10) where anti_FA=0 everywhere → the criterion
   degenerates to "maximize F1" → pushes β to the boundary. A faithful strong
   baseline would extend the grid and select on an anti-inclusive set.
4. **Magnitude mismatch vs the other arms.** JEPA/CTC arms inject at α=4.0; the LM
   arm injects at up to β=8.0×weight (2× magnitude). At N=0 the LM arm's recall
   (0.69) *exceeds* `always_boost`'s (0.3375) purely because of the 2× boost — the
   "ceiling" arm is not a ceiling for it. Comparisons of recall/B-WER across arms
   are therefore not operating-point-matched.
5. **Weak LM.** Char-4-gram on 100h is a weak prior (NGPU-LM uses a neural LM;
   KMP uses large-text KenLM). Minor: weights only modulate magnitude in [0.05, 1].
6. Greedy-only (WS5 ledger honestly logs "beam not run" as a declared violation);
   shallow-fusion literature shows larger gains under beam search.

**Is it a strawman?** Not *deliberately* — the docstring is honest ("LM-weighted
hotword boosting … NO acoustic verification gate — that is the point of the
contrast"), the family contrast (ungated vs gated) is exactly the paper's motivation,
and the sanity infrastructure exists. But as written it **understates the strong
version of the family**: prefix-constrained boosting + proper β tuning would look
better, and a reviewer can fairly say "you beat a naive boosting variant, not
TurboBias/Harding23-style constrained boosting."

**Faithful-version requirements.**
- (a) Rename to what it is: "LM-weighted static hotword boosting (ungated)".
- (b) Extend β grid beyond 8; select on a subset that includes enough anti items to
  make anti_FA informative; report β-sensitivity.
- (c) Magnitude-match (α=4 for all arms) or report recall-vs-false-accept curves
  per method instead of single points.
- (d) Strongest form: prefix-trie-constrained boosting on the Whisper logits
  processor (track per-item generated prefix; feasible, moderate effort) as a
  `lm_boost_constrained` variant arm.
- (e) zh parity: a zh char-LM on AISHELL-1 train transcripts is trivial to add;
  currently the arm is EN-only.

### 2.2 `ctc_ws_gate` — verdict: **PARTIAL** (mechanism faithful & verified; method is an adaptation; the observed weakness is REAL, not a bug — see §3.1)

**Original method.** Andrusenko et al., "Fast Context-Biasing for CTC and Transducer
ASR models with CTC-based Word Spotter", Interspeech 2024 (arXiv:2406.07096;
implemented in NVIDIA NeMo). Pipeline: (1) build a **context graph** = trie of bias
list × CTC transition topology; (2) **beam-search decode** CTC log-probs against the
graph (new hypothesis at root every frame; tuned blank threshold β_thr, non-blank
threshold γ_thr, cb_w/ctc_w weights, beam_thr); (3) overlap resolution (best score
per overlapping interval); (4) **false-accept suppression by comparing spotted
candidate scores against the greedy CTC decoding result** — the spotted word only
replaces the greedy counterpart in its frame interval if it wins (the cloud→cuda
problem); (5) the spotter *biases the same CTC/RNN-T decoder* that recognizes.
Reported: GTC (Greek), F-score 0.87 vs pyctcdecode 0.79.

**What we implemented** (`ws2_arms.py::ctc_alignment_scores` + `run_ws2_sota.py`):
off-the-shelf `wav2vec2-base-960h` frame posteriors → per-candidate-word **blank-
aware CTC Viterbi alignment score** (B/E states; E→E transition requires character
change = CTC repeat-collapse; running best-prefix max; trailing blanks absorbed) →
length-normalized (mean log-prob/char) → threshold at the **same target FPR (1%)**
and **same negative pool rule** as the CAR word gate → surviving words injected into
frozen Whisper-large-v3 via the same logits fusion at α=4.0.

**Line-level comparison of the DP** (reviewed in this audit): the recurrence is a
correct CTC word-alignment score — `B[t,l] = logP(blank|t) + max(B,E)[t−1,l]`;
`E[t,l] = logP(c_l|t) + max(B[t−1,l−1], E[t−1,l−1] if c_l≠c_{l−1})`; score = max
over frames of the final-character state. Padding masked by length; blank id
resolved empirically (decode-coherence CER scan: blank=0 → CER 0.134, all other
candidates ≥2.4 — decisive). **No implementation bug found.**

**Deviations from the original (specific):**
1. **No context graph / no beam decoding over hypotheses** — per-word independent
   alignment scores instead of graph-constrained beam search.
2. **No overlap resolution** (moot without the graph, but the candidate set differs).
3. **The paper's actual false-accept mechanism is omitted**: comparison of spotted
   scores against the *greedy decoding result within the utterance*. This is the
   component most relevant to precision — the very dimension JEPA-Bias claims to
   improve. Our gate uses a pooled absolute-score quantile instead.
4. **Different role**: the paper's CTC-WS *biases a CTC/RNN-T decoder* (same-model
   posteriors, in-domain); ours is a *verification gate feeding a different frozen
   ASR* (Whisper, AED). The ws2 docstring discloses this ("Tier-1-style spotter-score
   gate under the unified protocol") — good — but the arm name `ctc_ws_gate` in
   tables implies the paper's method.
5. **Off-the-shelf base-960h** (95M params, English, natural LibriSpeech) on
   TTS-inserted audio vs the paper's in-domain (Greek GTC) model. Disclose.
6. Length normalization is our choice (paper uses accumulated scores + tuned
   thresholds); probe-verified not to change conclusions (§3.1).

**Verdict rationale**: the arm is a *faithful-in-mechanism, adapted-in-protocol*
representative of "CTC spotter scores as a gating signal" — a real published
gating-signal family (our survey lists CTC-WS spotter score as one of the heuristic
gates). It is NOT a strawman in the car_baseline sense (nothing was weakened on
purpose; sanity gates exist and passed). But claims must be scoped: we ran a
CTC-spotter-score gate, not Andrusenko24's system.

**Faithful-version requirements.**
- (a) Rename in tables: "off-the-shelf CTC spotter-score gate (CTC-WS-inspired)".
- (b) Optional faithful-gate variant (EN): add the two omitted precision-relevant
   components — context-graph/beam candidate scoring and **first-pass comparison**
   (we already cache unbiased Whisper first-pass hypotheses via
   `run_ws2_sota._first_pass`; comparing candidate scores against first-pass
   presence is the natural analog of the paper's greedy-comparison step). NeMo's
   CTC-WS is public if a CTC/transducer base is acceptable (but that breaks the
   frozen-Whisper unified-harness clause — keep it as a separate reference arm).
- (c) zh parity: base-960h is English-only → the arm cannot run on AISHELL-1 as-is.
   Either scope the CTC arm to EN explicitly or choose a zh CTC model
   (e.g., MMS/Wenet zh CTC) and re-run `ctccal`.

### 2.3 `car_word_gate` / `car_utt_gate` — verdict: **STRAWMAN as an AFG-Bias representative** (confirmed; already known, quantified here)

**Original.** AFG-Bias (Wu, Zhao, Zheng, Fei, Yang; Interspeech 2026, wu26i,
pp. 4608–4612): **Cross-Modal Acoustic Retrieval** = a *trained* audio–text
cross-modal embedding space; sliding windows + token-level max cosine + max-mean
aggregation; plus an **Acoustic-Fusion Gate** (BCE-trained) + sparse-mask logits
fusion into frozen FireRedASR. Reported: relative CER −51.0%, OSUM −74.1%,
AISHELL-1 hotword F1 +5.4 (⚠ their protocol, not comparable).

**Ours** (`car_baseline.py`): hand-crafted mel-cosine **coverage** similarity
(TTS-rendered word templates vs sliding utterance windows, per-frame max + mean
over template frames, DC-centered), threshold-quantile gate at target FPR, same
fusion path. The docstring's honest-status paragraph is exactly right: the trained
retrieval space is not public; this is a labeled simplified reimplementation of the
CAR *idea*.

**Specific deviations**: (1) no trained cross-modal retrieval (hand-crafted
similarity; retrieval R@5 collapses 1.0→0.078 at N=100 in our own diagnostics —
the proxy's retrieval is far weaker than a trained space would be); (2) no BCE-
trained gate (fixed quantile threshold instead); (3) different base model
(Whisper vs FireRedASR); (4) TTS-template domain vs the paper's trained embeddings.

**Consequence for the paper**: every v2-core contrast (`jepa_*_gate` vs
`car_*_gate`, all the ΔAUC/Δrecall/ΔB-WER bootstrap CIs, the WS3 zh replication)
is internally valid **as "calibrated gate vs hand-crafted heuristic acoustic-
evidence gate"** — that claim stands on its own and is still the paper's core
contribution. The claim **"JEPA-Bias beats AFG-Bias" is NOT supported** by these
runs and must not appear. Options, in increasing effort:
- **(A) Relabel** (zero GPU): call the arms "CAR-style heuristic gate
  (AFG-Bias-inspired)"; state plainly that AFG-Bias's trained retrieval space is
  not public and a faithful reimplementation is out of scope. Cite AFG-Bias for
  positioning only (Tier-3 style).
- **(B) Faithful-ish reimplementation**: train a CLAP-style audio–text retriever
  on TTS-rendered hotwords + LibriSpeech/AISHELL backgrounds (real work: training
  data + GPU), then a BCE gate — this would be "AFG-Bias-style, our training data",
  still not the paper's system, but a much stronger foil.
- **(C) Drop from the main table** and keep as an internal heuristic reference.
Recommendation: **(A) now, (B) if a reviewer demands it** — and note that the
paper's *scientific* claim (calibrated probability gate beats heuristic gates at
controlled false-accept) does not depend on beating AFG-Bias specifically.

### 2.4 Tier-2 catalogued set — status: **planned, not implemented, not run** (no strawman risk; no coverage either)

Attribution verification performed for this audit:

- **CBCB** = Yang et al., "Contextual Biasing with Confidence-based Homophone
  Detector for Mandarin End-to-End Speech Recognition", Interspeech 2024
  (isca-archive.org/interspeech_2024/yang24j_interspeech). Registry description
  ("confidence 變異係數檢測＋級聯 SF") matches the paper (confidence-based
  homophone detector + syllable bias model). Attribution ✅. Mandarin-only →
  belongs to the zh side, which currently has NO Tier-2 arms run.
- **Trie deep biasing + SF** = Le et al., "Contextualized Streaming End-to-End
  Speech Recognition with Trie-Based Deep Biasing and Shallow Fusion", Interspeech
  2021 (le21; arXiv:2104.02194). Attribution ✅. **Registry correction**: the note
  "Meta 未公開碼" is inaccurate — facebookresearch/fbai-speech contains
  `is21_deep_bias` (config files replicating their LibriSpeech results), though it
  targets their internal Conformer streaming model, not a standalone runnable
  implementation. A Whisper-side analog = prefix-trie-constrained boosting (same
  fix as §2.1(d)) — one implementation could serve both baseline fixes.
- **Dyn Vocab / 動態詞表激活**: registry attribution "P&A 2025" with reported
  −28.31%/−23.49% WER and −72.04%/−75.69% phrase WER could NOT be verified to any
  specific paper in this audit. Closest verified candidates: Lin et al.,
  "Contextualized ASR with Dynamic Vocabulary Prediction and Activation",
  Interspeech 2025 (lin25g; EN/JA phrase-level) and arXiv:2405.13344 (phrase-token
  dynamic vocabulary, EN/JA). **Flag for M1 verification** — do not cite the
  reported numbers until the source paper is confirmed.
  **RESOLVED (M1, 2026-12-26)**: the source paper IS Lin, Huang, Ren, Yang,
  Xie, "Contextualized Automatic Speech Recognition with Dynamic Vocabulary
  Prediction and Activation", *Proc. Interspeech 2025*, pp. 3174-3178,
  doi:10.21437/Interspeech.2025-1785 (ISCA `lin25g_interspeech`;
  arXiv:2505.23077) — "P&A" was the method abbreviation (Prediction &
  Activation), NOT a venue; it is not TASLP. The reported numbers match the
  abstract VERBATIM (−28.31%/−23.49% rel WER; −72.04%/−75.69% phrase WER).
  Caveat: the paper's own §1 intro says 28.26%/71.16% — an internal
  inconsistency; cite the abstract/Tables 2+4 (28.31%/72.04%). arXiv:2405.13344
  is a related earlier work (static-vocabulary subword-decomposition critique),
  NOT the source of these numbers. Arm implemented as `dvpa_conf_gate`
  (§2.3 activation-rule adaptation, EN track; deviations D1-D3 in
  docs/DVPA_ARM_NOTES.md); registry venue corrected to "Interspeech 2025".
- **PRISM** = Mittal et al., "Speech-enriched Memory for Inference-time Adaptation
  of ASR Models to Word Dictionaries", EMNLP 2023 (aclanthology.org/
  2023.emnlp-main.916; IBM). Attribution ✅ (inference-time, no training — matches
  registry "免重訓").

Since none of these are run, **no comparison claim involving them is currently
made or possible** — that is the safe state. The risk is the opposite: the paper's
"multi-SOTA" framing implies coverage that does not exist (§1.3). Decision needed:
implement ≥1 Tier-2 faithfully (most feasible on EN: trie-constrained boosting;
most relevant on zh: CBCB, but it requires training their confidence detector) or
re-scope the comparison section as "unified-harness comparison against
decoding-side-boosting, CTC-spotter-gate, and CAR-style heuristic gates + controls".

### 2.5 Other registry hygiene findings

- **X-LANCE** is registered Tier-1 ("rerun", public code) but nothing is implemented
  or run — Tier-1 strategy promises reruns; an unfulfilled Tier-1 entry invites the
  same reviewer attack as a strawman. Demote or implement.
- **Base models**: cbias-style claims want ≥2 bases; only Whisper-large-v3 is run.
  Either run a second base or scope claims to Whisper.

---

## 3. Plausibility cross-check of reported numbers

### 3.1 `ctc_ws_gate`: pooled AUC 0.4952 ≈ chance — misimplementation or genuine?

**Verdict: genuine property of (off-the-shelf base-960h + TTS-inserted domain +
pooled absolute-threshold protocol) — NOT a misimplementation.** Evidence:

1. **Mechanism verified independently**: blank-id selection decisive by
   decode-coherence CER scan (blank=0 → CER 0.134; every other candidate ≥ 2.4 —
   `ctc_hybrid.json`); per-row spoken-vs-random control AUC **0.816** mean / 0.609
   min over 40 rows (spoken transcript words out-score random pool words *within*
   the same utterance) — a broken DP/blank/forward would sit at ~0.5.
2. **DP reviewed line-by-line** (§2.2): correct blank-aware CTC alignment with
   repeat-collapse constraint and best-prefix max. No bug found.
3. **Normalization probes** (repo-logged): raw / length-norm / centered / z-score /
   rank / sqrt-T variants ALL give pooled AUC 0.51–0.57 → the weakness is not a
   score-scale artifact fixable by normalization.
4. **The pooled-vs-per-row gap (0.495 vs 0.816) is the signature of utterance-level
   score-scale swamping**: absolute CTC alignment scores vary by orders of magnitude
   across utterances (energy, rate, encoder activation), so a single global
   threshold cannot separate query-vs-distractor when pooled, even though
   within-utterance relative signal is real. The original Andrusenko24 pipeline
   never pools absolute scores across utterances — it uses tuned per-frame
   thresholds **and within-utterance comparison against the greedy decode**
   (§2.2 deviation 3). Our protocol chose pooled-quantile thresholding for
   condition-alignment with the CAR gate; that choice is defensible but is *not*
   how the original method controls false accepts.
5. **Domain mismatch is real**: base-960h is trained on natural LibriSpeech read
   speech; our positives are TTS-rendered insertions. The paper's spotter is
   in-domain (GTC Greek, their own model).

**Implication for the paper (important, cuts both ways):**
- SUPPORTED claim: "off-the-shelf CTC spotter scores, under a pooled
  absolute-threshold gate on this insertion benchmark, are weak (gate AUC 0.66,
  FPR@95%TPR 0.94; e2e recall 0.19–0.21 at strict 1% FPR with anti-FA 0.000)".
  This is honest and still useful: it shows a published gating-signal family is
  weak *as a plug-in gate* under a controlled-FPR protocol.
- NOT SUPPORTED claim: "CTC-WS (Andrusenko et al. 2024) is weak / we beat CTC-WS".
  Their system's precision mechanism (greedy-comparison) was deliberately not
  ported, their model is in-domain, and their base is a CTC decoder, not frozen
  Whisper. A faithful port could plausibly do better than 0.66 gate AUC — we
  cannot know without running it (§2.2(b)).
- The e2e numbers are internally consistent with "weak-but-real signal + strict
  1% FPR threshold": gate fires rarely (TPR@1%FPR = 0.18 on calibration), giving
  recall ≈ 0.19–0.21 (vs no_gate 0.117) with anti-FA 0.000. Plausible, no red flag.

### 3.2 `lm_shallow_fusion` numbers

- N=0: recall 0.69 / F1 0.202 / B-WER 0.353 — high recall + collapsed precision is
  the expected signature of an over-strong static boost (β=8 at grid boundary,
  §2.1(3)); internally consistent (implied precision ≈ 0.12).
- Large-N collapse (anti_FA 0.05, B-WER 2.67 at N=2000) is **partly genuine**
  (ungated boosting does over-bias — the paper's motivation, and even TurboBias
  degrades at 20K words) and **partly artifact** (no prefix constraint + boundary
  β + 2× magnitude). Do not present the N=2000 B-WER 2.67 as "what LM shallow
  fusion does at scale" — present it as "what unconstrained β=8 static boosting
  does", and add the constrained/tuned variant before making family-level claims.
- The commit-message honest-anomaly note ("lm_shallow_fusion B-WER explosion") is
  the right framing; keep it.

### 3.3 Magnitude mismatch across arms (fair-comparison issue)

`always_boost` injects at α=4.0; `lm_shallow_fusion` at up to 8.0×weight;
`ctc_ws_gate`/JEPA arms at α=4.0. The LM arm therefore does not sit "between
no_gate and always_boost" on the boost-magnitude axis at N=0 (its recall exceeds
the supposed ceiling). Recommendation: report per-arm **recall-vs-false-accept
tradeoff curves** (or magnitude-match all arms) so "strongest baseline" claims in
the success criteria (proposal P-b/P-d) are made at comparable operating points.

### 3.4 CAR numbers

Known and already honestly reported (gate AUC 0.57–0.66 ≈ weak; retrieval R@5
collapse with N). No new misimplementation signal beyond §2.3 — the weakness is
inherent to the hand-crafted proxy, which is why it cannot represent AFG-Bias.

---

## 4. Fair-comparison setup (datasets / protocol / backbone)

**What is already aligned ✅** (verified in code, not just docs):
- Same datasets as JEPA-Bias: EN = LibriSpeech rare5k-derived insertion sets
  (test-clean backgrounds; train/gate/e2e word blocks pairwise disjoint);
  zh = AISHELL-1 insertion sets (WS3). No baseline was run on its own paper's
  data — all comparisons are on OUR data. ✅
- Same frozen Whisper-large-v3 for every arm's transcription; same bias lists
  (`run_v2_core.bias_lists_for`, seeded), same subsets, same anti-context sets,
  same logits-fusion injection path, same `evaluate_block` metrics; WS2 arms
  consume the v2 caches directly (`run_ws2_sota` merges at analysis). ✅
- CTC gate threshold: same negative pool + same raw-quantile target-FPR rule as
  the CAR word gate (condition alignment explicitly coded in `stage_ctccal`). ✅

**Per-baseline condition-alignment gaps:**

| Arm | Datasets | Protocol | Backbone | Gap to fix |
|---|---|---|---|---|
| `lm_shallow_fusion` | EN only | aligned; β selection subset too small (anti_FA degenerate) | aligned (fusion) | zh LM arm; β grid/selection fix; magnitude-match or curves; optional prefix-constrained variant |
| `ctc_ws_gate` | EN only (base-960h is EN-only) | aligned (same neg pool/FPR); omits paper's greedy-comparison precision step | adapted (gate → Whisper injection; disclosed) | rename; optional faithful-gate variant; zh needs a zh CTC model or explicit EN scope |
| `car_*_gate` | EN + zh ✅ | aligned | adapted (proxy) | relabel or reimplement (§2.3 A/B/C) |
| Tier-2 (CBCB/Trie/DynVocab/PRISM) | CBCB ✅ (2026-12-26); DynVocab arm WIRED (dvpa_conf_gate, EN, GPU pending); Trie/PRISM none run | — | — | Dyn Vocab attribution FIXED (Interspeech 2025, lin25g); run dvpa stages or re-scope claims |

**Backbone caveat to state in the paper**: every original method targets a
different decoder (CTC-WS: CTC/RNN-T + NeMo; shallow fusion: WFST beam; AFG-Bias:
frozen FireRedASR LLM-ASR). Porting their *signals* into the frozen-Whisper
unified harness is exactly what the repo's Tier strategy prescribes and is fine —
but the paper must say baselines are **adapted representatives under one harness**,
not the published systems, and must not place their self-reported numbers next to
our tables (the registry/⚠ discipline already enforces this for Tier-3; extend the
same discipline to Tier-1/2 arm *names*).

---

## 5. What MUST be fixed before the comparison is valid (priority order)

**P0 — blocking (claim-scope fixes, no GPU needed):**
1. **CAR arms**: relabel to "CAR-style heuristic gate (AFG-Bias-inspired)"; remove
   any "vs AFG-Bias" wording from claims/abstract; add the §2.3 honest-status
   paragraph to the paper. (Or commit to option B reimplementation.)
2. **`ctc_ws_gate`**: rename to "off-the-shelf CTC spotter-score gate
   (CTC-WS-inspired)"; cite Andrusenko24 as inspiration, not as the run system;
   state the omitted components (§2.2 deviations 1–3) and the base-960h/TTS-domain
   caveat; scope the weakness claim per §3.1.
3. **`lm_shallow_fusion`**: rename to "LM-weighted static hotword boosting
   (ungated)"; disclose β boundary-selection + 2× magnitude mismatch; scope claims
   to the ungated-boosting foil.
4. **Re-scope "multi-SOTA"**: the comparison is {boosting proxy, CTC-score gate,
   CAR-style heuristic gate, controls} on EN, and {CAR-style gate, controls} on zh
   — say exactly that (or fix P1 items to earn the broader wording).

**P1 — strengthens the paper (moderate GPU/engineering):**
5. β grid extension + anti-inclusive selection + magnitude-matched (or
   curve-based) comparison for the LM arm; optionally prefix-constrained boosting
   variant (also serves as the Le-2021-trie analog, §2.4).
6. Faithful CTC-gate variant: add first-pass-comparison (and optionally
   context-graph beam) scoring on top of the existing spotter cache — moderate
   effort, reuses `_first_pass` + cached hybrid scores.
7. zh parity for the two WS2 arms (zh LM trivial; zh CTC needs model choice) or
   explicit EN-only scoping of the Tier-1 comparison.
8. Registry hygiene: fix Le-2021 code-availability note (fbai-speech repo exists);
   ~~verify Dyn Vocab attribution before citing its numbers~~ DONE 2026-12-26
   (Lin et al., Proc. Interspeech 2025, lin25g; numbers match abstract verbatim);
   demote or implement X-LANCE; decide second-base-model scope.

**P2 — optional:**
9. Faithful AFG-Bias-style trained retriever + BCE gate (§2.3 option B) if a
   reviewer demands an AFG-Bias-adjacent number.
10. Implement one Tier-2 arm end-to-end (CBCB for zh relevance, or trie-boosting
    for EN) to make "multi-SOTA" literally true.

**Not in need of fixing (verified sound)**: the unified-harness protocol itself;
the CTC DP/blank mechanism and its sanity gates; the threshold condition-alignment
between CAR and CTC gates; `occurrence_ker` implementation; the Tier-3 citation
isolation discipline; the v2-core internal contrasts (JEPA vs CAR-proxy vs
controls), which remain valid under the relabeled claims.

---

## 6. References (sources consulted for this audit)

Verified during this audit (2026-12-24):
- **CTC-WS**: Andrusenko, Laptev, Bataev, Lavrukhin, Ginsburg. "Fast Context-Biasing
  for CTC and Transducer ASR models with CTC-based Word Spotter." Interspeech 2024.
  https://www.isca-archive.org/interspeech_2024/andrusenko24_interspeech.html ・
  arXiv: https://arxiv.org/abs/2406.07096 ・ implementation: NVIDIA NeMo (per paper).
- **Shallow fusion (E2E contextual biasing)**: Zhao et al. "Shallow-Fusion
  End-to-End Contextual Biasing." Interspeech 2019.
  https://www.isca-archive.org/interspeech_2019/zhao19d_interspeech.html ・
  arXiv: https://arxiv.org/abs/1906.09292
- **CBCB**: Yang et al. "Contextual Biasing with Confidence-based Homophone
  Detector for Mandarin End-to-End Speech Recognition." Interspeech 2024.
  https://www.isca-archive.org/interspeech_2024/yang24j_interspeech.html
- **Trie deep biasing + SF**: Le et al. "Contextualized Streaming End-to-End Speech
  Recognition with Trie-Based Deep Biasing and Shallow Fusion." Interspeech 2021.
  https://www.isca-archive.org/interspeech_2021/le21_interspeech.html ・
  arXiv: https://arxiv.org/abs/2104.02194 ・ configs:
  https://github.com/facebookresearch/fbai-speech/tree/master/is21_deep_bias
- **PRISM**: Mittal et al. "Speech-enriched Memory for Inference-time Adaptation of
  ASR Models to Word Dictionaries." EMNLP 2023.
  https://aclanthology.org/2023.emnlp-main.916/
- **AFG-Bias**: Wu, Zhao, Zheng, Fei, Yang. "AFG-Bias: Acoustic-Fusion-Gated
  Biasing for Plug-and-Play Hotword Customization in LLM-Based ASR." Interspeech
  2026, pp. 4608–4612. https://www.isca-archive.org/interspeech_2026/wu26i.html
  (title/authors/pages confirmed via ISCA archive + citing literature).
- **Dyn Vocab (attribution RESOLVED 2026-12-26 — citable)**:
  Lin, Huang, Ren, Yang, Xie. "Contextualized Automatic Speech Recognition
  with Dynamic Vocabulary Prediction and Activation." *Proc. Interspeech
  2025*, pp. 3174-3178. doi:10.21437/Interspeech.2025-1785.
  https://www.isca-archive.org/interspeech_2025/lin25g_interspeech.html ・
  arXiv: https://arxiv.org/abs/2505.23077 ・
  related (NOT the source): arXiv:2405.13344 (phrase-token dynamic vocabulary)

Taken from the repo's own survey (`docs/RESEARCH_DIRECTION_SURVEY.md`, not
independently re-verified here): TurboBias arXiv:2508.07014; Harding 2023 (harding23);
NGPU-LM/KMP (IS 2024–2025); cbias arXiv:2612.12661; KeyASRBench arXiv:2611.10852.

---

## 7. Audit meta

- Files reviewed: `experiments/ws2_arms.py`, `experiments/run_ws2_sota.py`,
  `experiments/car_baseline.py`, `experiments/run_v2_core.py`,
  `experiments/run_v2_zh.py`, `experiments/run_pivot_e2e.py` (CAR sliding scorer),
  `experiments/whisper_asr.py` (fusion/injection), `src/jepa_bias/benchmarks/
  registry.py`, `src/jepa_bias/eval/cbias_harness.py`, `src/jepa_bias/eval/
  e2e_eval.py` (occurrence_ker), `src/jepa_bias/integration/{logits_fusion,
  dyn_vocab}.py`, docs (`V2_FULL_EXPERIMENT_PROGRAM.md`, `PROGRESS_REPORT.md`,
  `WS2_TIER3_CITATIONS.md`, `RESEARCH_DIRECTION_SURVEY.md`, `proposal.md`),
  outputs (`ws2/*` tables + `ctc_hybrid.json` + `lm_beta.json`,
  `v2_ws5_suite/ws5_conditions_alignment.json`).
- No GPU runs, no code changes: this is a documentation/claims audit. Suggested
  follow-up commits: arm renames in table builders + registry notes (P0), then the
  P1 items as engineering tasks.
