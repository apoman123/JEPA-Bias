# AFG-Bias → Whisper-large-v3: Faithful Adaptation Design

**Status**: IMPLEMENTED. This document records the adaptation design, the cross-modal-space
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

**Training data**: inserted train items (hotword at known span) + paper-style dynamic
span sampling is replaced by our inserted-set construction (auto-built, hotwords with
known spans) — documented deviation. Teacher forcing on the corrected reference (base
text + hotword inserted at uniform-rate position, same approximation the harness uses).
Hotword token positions located via tokenizer offset mapping (overlap rule).

**Inference integration**: per item — encoder pass → P_a frames → CAR scores over the
harness bias list (vectorized Eq. 1–2) → top-K → LSTM/attention precompute (C, masks) →
generate with a hook-captured decoder hidden state feeding a per-step learned-bias logits
processor: `scores += α · M ⊙ ReLU(W_vocab(p_t·C)+b_vocab)`. Hook↔processor alignment
verified 1:1 on the server (transformers 5.27.1). Injection list for harness gate metrics
= CAR top-K words.

## 4. τ calibration

The paper's τ=3 is in *adapter frame units* (frame rate unstated). Whisper's encoder grid
is 50 fps (20 ms/frame). We calibrate τ per language from measured TTS subword durations
(median word duration / median subword count / 0.02 s), clipped to [3, 16], and report a
retrieval-AUC sensitivity sweep on the TRAIN split (deployment-matched: true hotword vs
20 distractors scored on the same full utterance). Selected τ is written to the
checkpoint config.

## 5. Deviations from the original (honest flags)

1. **Shared space is LEARNED, not inherited.** The single largest deviation: Whisper has
   no adapter space; we train contrastive projectors on TTS + inserted-span data. Retrieval
   quality is bounded by that training data (thousands of words, not web-scale pretraining).
2. **τ recalibrated** for Whisper's 50 fps grid (paper τ=3 not directly transferable).
3. **K-aggregation in Eq. 6**: paper's `W_vocab(p_t·C)` is ambiguous for K>1 hotwords. We
   sum per-hotword projections under the union sparse mask (each hotword's bias confined to
   its own subword token IDs before summation) — a strictly-targeted reading.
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

## 6. Compute / feasibility

- GPU1 only (97 GB free, idle at start). Whisper-large-v3 fp16 ≈ 3–6 GB; projectors +
  HotwordModule ≈ <100 MB; per-step W_vocab matmul (B·K,256)@(256,51866) ≈ trivial.
- Feature caching (encoder passes + teacher-forced decoder hidden states) makes projector
  and module training minutes-scale; generation dominates wall time.
- Estimated full pipeline: ~2–4 GPU-hours per language (cache + train + α-select + e2e
  grid). Feasible on available compute — **no infeasibility fallback needed**.

## 7. Results

(Filled in after server runs — see `outputs/experiments/afgbias_baseline/` on the server
and the comparison table committed with the results.)