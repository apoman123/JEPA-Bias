# AFG-Bias → Whisper-large-v3: Faithful Adaptation Design

**Status**: IMPLEMENTED — but **SUPERSEDED as headline baseline (2026-12-24 pivot)**.
Per `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` §0.2 and WS-C task C4.1, the results in §7 of this
document are retained as **DEVIATION/ABLATION evidence**, NOT a headline baseline: they are
the root-cause demonstration of the **learned-space (~1.3–2.8k words) data-scale limitation**
vs the **web-scale pretrained adapter geometry** the original AFG-Bias rides on —
EN recall-inert (0.117–0.140 ≈ no_gate at every N; clean causal conversion estimate ≈ 0.003
at N=0), zh converts where retrieval is strong (retr@5 0.77 → recall 0.413 @ N=100; 3 seeds;
retrieval@5 on unseen e2e words: 0.35 EN / 0.77 zh). This contrast **directly motivates the
WS-A faithful reproduction** on the original backbones (FireRedASR/OSUM/Kimi native adapter
space, web-scale training). Cite these numbers only in the deviation/ablation section with
that framing; do not present them as "AFG-Bias" results or as a comparison baseline.

This document records the adaptation design, the cross-modal-space
solution, every deviation from the original paper, and honest compute/feasibility notes.

**Original**: AFG-Bias (Interspeech 2026, wu26i) — "Acoustic-Fusion-Gated Biasing for
Plug-and-Play Hotword Customization in LLM-Based ASR." Published numbers: FireRedASR /
OSUM / Kimi backbones on their own domains. **No published AFG-Bias numbers exist on
Whisper** — our numbers are a faithful *mechanism* adaptation evaluated on OUR protocol,
not a reproduction of the paper's tables.

---

## 1. The core challenge

AFG-Bias's CAR (Cross-Modal Acoustic Retrieval, §2.2) requires a **shared cross-modal
space** supplied by the LLM-ASR *adapter*: acoustic adapter features `E_s` (T×d, T-frame
L2-normalized) and hotword subword embeddings `E_h` (L×d, from the LLM vocabulary) live in
the SAME metric space, so cosine similarity is meaningful. Token-level sliding-window
alignment (Eq. 1–2) then retrieves candidate hotwords.

**Whisper-large-v3 has no such space.** Its encoder hidden states (1280-d, 50 fps, 1500
frames for 30 s) and decoder token embeddings (51866×1280) are connected only through
cross-attention — they are NOT in a shared cross-modal metric space. A naive cosine
between encoder frames and decoder embeddings is uninformative (verified: near-chance).

## 2. Chosen approach: (a) trained contrastive cross-modal projector pair

We create the equivalent shared space by **training two lightweight projectors** into a
common 256-d space (AFG's HotwordModule inner dim):

- **Acoustic projector** `P_a`: Whisper encoder last-hidden (frozen, 1280-d) → MLP
  (1280→512→256) → per-frame L2 norm. Frames are restricted to the *valid* encoder frame
  range (audio duration × 50 fps); padded-region frames are excluded (they carry no speech
  signal and would corrupt the sliding-window max).
- **Text projector** `P_t`: frozen Whisper decoder `embed_tokens` rows for the hotword's
  subword token IDs (bare encoding) → MLP (1280→512→256) → per-subword L2 norm.

**Contrastive training (InfoNCE, temperature 0.1, batch 256)** on two positive sources,
restricted to TRAIN-block words + distractor-pool words (never gate/e2e block words —
word-list isolation discipline preserved):

1. **Isolated TTS renderings** (`piper_cache` EN 1300 words × 4 voices; `tts_cache_zh`
   zh 1900 words × 4 voices): whole-utterance acoustic pooling ↔ word subword embedding.
2. **Inserted train items** (EN/zh 3000 each, ~2400 with known `pos_span_s`): span-restricted
   frame pooling ↔ occurrence word embedding; same-utterance other-occurrence words and
   in-batch words serve as negatives (duplicate-word pairs masked out of negatives).

This mirrors CLIP-style two-tower alignment. The text side stays anchored to the
**backbone's own subword embeddings** (faithful to "normalized hotword subword embeddings"
from the backbone), so compositionality lets CAR generalize to unseen (e2e-block) words.

### Why not (b) cross-attention as the evidence signal?
Whisper's encoder-decoder cross-attention is decode-step-dependent and gives no
utterance-level candidate-ranking space; per-candidate decode probes would be O(N)
generations (infeasible at N=1000–2000 bias lists). The projector route preserves the
paper's *mechanism* (frame-level cosine retrieval, Eq. 1–2) exactly, changing only where
the shared space comes from.

## 3. Faithful mechanism on Whisper

| Paper component | Our Whisper realization |
|---|---|
| E_s: adapter acoustic features | Frozen encoder last-hidden → P_a → per-frame L2 norm, valid frames only |
| E_h: LLM subword embeddings | Frozen decoder embed_tokens rows → P_t → per-subword L2 norm (bare encoding) |
| Eq. 1: S_i(p)=max_{k<τ} cos | Implemented verbatim (sliding-window max cosine per subword) |
| Eq. 2: score=(1/L)Σ_i max_p | Implemented verbatim (max-mean over offsets) |
| τ=3 (adapter frames) | **Recalibrated** for Whisper's 50 fps grid (see §4) |
| Top-K=5 → unidirectional LSTM | K=5, per-hotword 1-layer unidirectional LSTM over subword seq, final hidden = H_k |
| C=LayerNorm(H+HotWordAttn(H,A)) | Verbatim; A = projected encoder frames (valid) |
| g_t=AcousticAttn(h_LLM_t,A) | h_LLM_t = Whisper **decoder** last-hidden at step t (frozen, via hook); query proj 1280→256 |
| p_t=σ(GateMLP(h⊕g)) | Verbatim; GateMLP input = raw h (1280) ⊕ g (256) → 256 → 1 |
| b=M⊙ReLU(W_vocab(p·C)+b_vocab) | W_vocab: 256→51866; **K-aggregation = sum of per-hotword masked projections** (paper eq. ambiguous for K>1; see §5) |
| L_hw=CE at hotword positions (pre-mask/ReLU) | Verbatim; teacher-forced decoder on corrected reference |
| L_gate=BCE(p,g_t), L=L_hw+0.2·L_gate | Verbatim (λ=0.2) |
| Inner dim 256, backbone FROZEN | Verbatim |
| Inference: Z_asr + α·b, α=0.4, K=5, τ=3 | Fusion verbatim; **α grid-selected** on harness subset criterion; τ recalibrated |

**Training data**: two sources for the HotwordModule, both restricted to
TRAIN-block + distractor words (word-list isolation strictly preserved):
(i) inserted train items (hotword at a known span; corrected reference = base
text + hotword at the uniform-rate position, same approximation the harness
uses for eval references); (ii) **TTS pseudo-items** — isolated renderings of
every pool word (ref = the word's own tokens, every position
hotword-aligned). The pseudo-items expand the bias-generation pathway's
vocabulary coverage ~4x (EN: 2422 in-context + 5200 isolated items over
~1300 words); without them the module only ever sees train-block hotwords
and the learned bias provably fails to transfer to unseen e2e words
(§8 diagnosis). Hotword token positions are located via tokenizer offset
mapping (overlap rule). Teacher forcing runs the frozen decoder on the
reference; `L_hw` is retrieval-conditional (items whose true hotword is not
in CAR top-K contribute only `L_gate`).

**Inference integration**: per item — encoder pass → P_a frames → CAR scores over the
harness bias list (vectorized Eq. 1–2) → top-K → LSTM/attention precompute (C, masks) →
generate with a hook-captured decoder hidden state feeding a per-step learned-bias logits
processor: `scores += α · M ⊙ ReLU(W_vocab(p_t·C)+b_vocab)`. Hook↔processor alignment
verified 1:1 on the server (transformers 5.27.1). Injection list for harness gate metrics
= CAR top-K words.

## 4. τ calibration

The paper's τ=3 is in *adapter frame units* (frame rate unstated). Whisper's encoder grid
is 50 fps (20 ms/frame). τ is calibrated per language by deployment-matched retrieval AUC
(true hotword vs 20 distractors scored on the same full utterance) — **on held-out-WORD
val pairs**, because in-sample (train-pair) AUC saturates at 1.0 once the projector fits,
which degenerates the selection to the grid minimum (observed: EN train-pair AUC = 1.0000
for every τ in {3..14}). The held-out curve is flat (EN: 0.8698→0.8747 across the grid);
selected EN τ=10 (≈200 ms/subword, consistent with BPE subword durations); zh selects
from its own calibration (smoke: τ=12 ≈ 240 ms/char, consistent with ZH_MS_PER_SYLLABLE).

## 5. Deviations from the original (honest flags)

1. **Shared space is LEARNED, not inherited.** The single largest deviation: Whisper has
   no adapter space; we train contrastive projectors on TTS + inserted-span data. Retrieval
   quality is bounded by that training data (thousands of words, not web-scale pretraining).
2. **τ recalibrated** for Whisper's 50 fps grid (paper τ=3 not directly transferable).
3. **K-aggregation in Eq. 6**: paper's `W_vocab(p_t·C)` is ambiguous for K>1
   hotwords. Implemented: `C_sum = Σ_k C_k` (by linearity this equals summing
   the per-hotword `W_vocab` projections, with `b_vocab` added once) and a
   single union sparse mask `M = ∪_k M_k` over the top-K subword token ids —
   the literal single-`W_vocab`/single-`b_vocab`/single-`M` reading. A
   per-hotword-masked-then-summed variant was considered and rejected: the
   per-hotword quantities are not what `L_hw` supervises (it supervises the
   raw summed projection), so per-hotword ReLU'd logits would be
   unsupervised quantities at inference.
4. **LSTM interpretation**: per-hotword unidirectional LSTM over its subword sequence,
   final hidden state = contextualized hotword vector (gives K×d as the paper states).
5. **h_LLM_t = Whisper decoder hidden states** (frozen), captured via forward hook during
   generation; teacher-forced during module training. Exposure bias (train teacher-forced,
   infer autoregressive) is inherent to the paper's own setup.
6. **α grid-selected** on the harness subset criterion (F1 − anti-FA) instead of fixed 0.4;
   the learned W_vocab bias is logit-scale, so the paper's 0.4 does not transfer directly.
   Grid includes 0.4.
7. **zh subwords are BPE pieces, sometimes byte-fallback** (e.g. 买卖双方 → 7 byte-pieces).
   We use the backbone's own tokenization (faithful to "backbone subword embeddings") and
   flag the noisier text-side geometry for rare CJK sequences.
8. **Training hotwords** come from our inserted train sets (TTS-rendered, known spans)
   rather than dynamic char-span sampling from natural transcripts. Word-list isolation
   (train/gate/e2e disjoint) is strictly preserved.
9. **No published AFG-Bias numbers on Whisper** exist to match; the paper's numbers are
   other backbones/domains. Our comparison is internal: JEPA-Bias vs faithful AFG-Bias on
   the same harness/protocol/datasets.
10. **Valid-frame slicing** of encoder output (duration×50 fps) — conv receptive-field
    bleed at boundaries (~2–3 frames) is negligible for max-statistics but noted.
11. **AFG does not use target-FPR threshold calibration** (that is the harness/jepa arms'
    discipline). AFG's native hallucination suppression is the learned gate + sparse mask.
    We report its native behavior; gate metrics are computed against the top-K injection
    list for harness comparability.

## 6. Compute / feasibility (ACTUALS)

- GPU1 only (NVIDIA RTX PRO 6000 Blackwell, 97 GB; Whisper fp16 ~4-6 GB resident).
  GPU0 (other tenant) never touched.
- EN full pipeline: 53 min wall (cache 8 + train 28 + score 4 + e2e 13).
- zh full pipeline: 60 min wall (cache 12 + train 38 + score 3 + e2e 7).
- Caches: encoder features + teacher-forced decoder hidden states on disk make
  re-runs minutes-scale; generation dominates. **No infeasibility fallback was
  needed** — the full faithful pipeline (projectors + module + retrieval +
  neural-bias decode) trains and evaluates end-to-end on available compute.

## 7. Results (real numbers, 3 seeds × full protocol)

Protocol: same bias lists / seeds (20261221-22-23) / subsets / corrected refs /
frozen-Whisper greedy decode / metric blocks as `run_v2_core.py` (EN) and
`run_v2_zh.py` (zh). Arm = `afgbias_whisper`. τ: EN 10, zh 3 (calibrated, §4).
α (subset criterion F1−anti-FA): EN 0.4, zh 0.8. Retrieval K=5.

### EN (LibriSpeech rare5k; recall / anti-FA)

| N | **afgbias_whisper** | no_gate | car_word (strawman) | jepa_word | jepa_utt | always_boost |
|---|---|---|---|---|---|---|
| 0 | **0.117** / 0.000 | 0.117 | 0.122 | 0.173 | 0.307 | 0.338 |
| 100 | **0.120** / 0.000 | 0.117 | 0.122 | 0.199 | 0.304 | 0.320 |
| 500 | **0.128** / 0.000 | 0.128 | 0.133 | 0.196 | 0.285 | 0.321 |
| 1000 | **0.140** / 0.000 | 0.140 | 0.140 | 0.202 | 0.140* | 0.318 |
| 2000 | **0.110** / 0.000 | 0.110 | 0.110 | 0.143 | 0.220 | 0.263 |

\* jepa_utt N=1000 collapsed to no_gate (gate_tpr 0.000 — known v2 anomaly).
AFG gate_tpr (= CAR retrieval recall@5): 1.000 / 0.353 / 0.149 / 0.093 / 0.060.
AFG overall WER ≈ no_gate at every N (0.113-0.140); anti-FA 0.000 everywhere.

### zh (AISHELL-1; recall / anti-FA / overall CER)

| N | **afgbias_whisper** | no_gate | car_word (strawman) | jepa_word | jepa_utt | always_boost |
|---|---|---|---|---|---|---|
| 0 | **0.352** / 0.000 / 0.372 | 0.302 | 0.318 | 0.365 | 0.544 | 0.630 |
| 100 | **0.413** / 0.004 / 0.570 | 0.302 | 0.306 | 0.362 | 0.302* | 0.477 |

\* jepa_utt zh N=100 collapsed (gate_tpr 0.000 — known anomaly).
AFG retrieval recall@5: 1.000 (N=0) / **0.772** (N=100). zh bias-region CER
improves (0.587→0.511) while non-bias CER degrades (0.575→0.933) — the same
recall-vs-background trade-off always_boost shows (CER 0.592).

### Bottom line (honest)

1. **False-accept suppression works in both languages** (FA 0.000-0.013): the
   learned gate + sparse mask do exactly what the paper claims for suppression.
2. **EN: the faithful AFG arm is recall-inert** (≈ no_gate at every N). Clean
   causal estimate (N=0, retrieval perfect by construction): bias conversion
   ≈ 0.003. Two quantified bottlenecks: (i) retrieval recall@5 on unseen e2e
   words is only 0.34-0.37 at N=100 (degrades with N); (ii) even on retrieval
   hits the learned bias rarely flips Whisper's argmax toward the hotword
   (§8 diagnostics).
3. **zh: the mechanism genuinely converts** where retrieval is strong (0.77@5):
   N=100 recall 0.413 > strawman car_word 0.306, > jepa_word 0.362, > collapsed
   jepa_utt 0.302; below always_boost 0.477 (which pays CER 0.592) and above
   no_gate 0.302. At N=0, jepa_utt (0.544) still leads AFG (0.352).
4. **vs JEPA-Bias**: EN N=100 — jepa_utt 0.304 vs AFG 0.120 (JEPA 2.5x);
   zh N=100 — AFG 0.413 vs jepa_word 0.362 / jepa_utt 0.302 (AFG best gated
   arm); zh N=0 — jepa_utt 0.544 vs AFG 0.352. The EN/zh split tracks the
   retrieval-quality split (EN retr@5 0.35 vs zh 0.77).
5. The strawman `car_word_gate` is confirmed near-inert in both languages
   (EN 0.122, zh 0.306 at N=100); the faithful arm strictly improves zh
   (+0.107 recall at N=100) and matches EN.

## 8. Mechanism diagnostics (why EN is inert, zh converts)

Recorded on 16 e2e pos items, bias list = [true word] (retrieval perfect):

- **v1 module (train-block words only)**: gate p̄=0.63 (uniformly open, band
  0.51-0.77); max ReLU(z) at masked ids ≈ 0.85; argmax flips 1/48 steps;
  hyps byte-identical to no-bias at α=0.4 → bias pathway inert on e2e words.
- **Fix attempt — vocabulary coverage** (TTS pseudo-items, ~1300 EN words as
  training targets, 4x coverage): v2 module: p̄=0.30 with band 0.025-0.62
  (discriminative gate), flips 15/48 (bias moves logits), max ReLU(z) ≈ 0.65
  (4.2) — but e2e recall unchanged (conversion still ≈ 0): the bias
  *direction* does not transfer to unseen BPE-subword words.
- **Conditional analysis (EN, s20261221)**: N=0 recall|hit 0.120 vs no_gate
  0.117 → conversion 0.003. N=100: recall|hit 0.190, recall|miss 0.084
  (< no_gate 0.117 — distractor-bias injection actively degrades decoding);
  hit/miss split is difficulty-confounded, so the N=0 number is the clean one.
- **Retrieval**: held-out-word pairwise AUC 0.87 (EN) / 0.98 (zh) vs strawman
  mel-template ≈ 0.60 — the learned space ranks far better pairwise, but
  top-5-from-100 on unseen words is 0.35 (EN) / 0.77 (zh). In-distribution
  module retrieval is 0.98 — the gap is word novelty, not mechanism.
- **τ calibration artifact found + fixed**: in-sample train-pair AUC saturates
  at 1.0000 for every τ (degenerate selection of τ=min); recalibration on
  held-out-word pairs gives flat honest curves (EN 0.870-0.875 → τ=10;
  zh 0.974-0.977 → τ=3).

**Root cause (deviation #1 materialized)**: the paper's CAR/gate ride on a
web-scale-pretrained adapter+embedding geometry; ours is contrastively trained
on ~1.3-2.8k words. Pairwise ranking transfers reasonably (AUC 0.87/0.98);
top-K ranking at N≥100 and bias-direction transfer to unseen words do not —
strongly language-dependent (zh character-ish subwords transfer, EN BPE
fragments do not). This is a data-scale limit of the faithful adaptation, not
an implementation defect: every mechanism component was verified working
(unit tests, hook alignment 1:1, gate discriminative, mask correct, FA
suppression perfect, in-distribution conversion ~1.0 on train words).