# PRISM feasibility verdict (M1 link verification + reimplementation assessment)

Date: 2026-12-26. Scope: registry entry `PRISM` (Tier 2, "ACL Anthology OA；M1 確認精確
link") — exact-paper confirmation and a rigor assessment of whether PRISM can be
faithfully reimplemented as a comparison arm on the unified JEPA-Bias harness
(EN = frozen Whisper-large-v3 via HF `generate`, ZH = frozen FireRedASR-LLM-L).

**Verdict: NOT IMPLEMENTED — partially feasible on EN only, and only by breaking
the unified-harness skeleton; infeasible (unfaithful) on ZH. Keep PRISM as
cite-only positioning. Do not force a strawman arm.**

## 1. Paper identification (M1 verification — CONFIRMED)

- Mittal, Sarawagi, Jyothi, Saon, Kurata (IBM Research + IIT Bombay).
  "Speech-enriched Memory for Inference-time Adaptation of ASR Models to Word
  Dictionaries." *Proceedings of the 2023 Conference on Empirical Methods in
  Natural Language Processing* (main), pp. 14820–14835, Singapore, Dec 6–10 2023.
- ACL Anthology: https://aclanthology.org/2023.emnlp-main.916/
  DOI: 10.18653/v1/2023.emnlp-main.916 (citation meta tags verified on the
  landing page; PDF text verified: pages 14820–14835).
- PRISM = "**Ada**Ptation of ASR at **I**nference-time using **S**peech-enriched
  **M**emory" (§1).
- Code: https://github.com/AshishMittal/PRISM contains ONLY the Entity-Rich
  benchmark dataset (CC BY-NC 4.0; audio via Google Drive). **No implementation
  code is released** — any reimplementation is from the paper text alone.
- Registry `reported` "實體錯誤 -36%" traces to §1/Table 2: up to 36% relative
  E-WER reduction on LibriSpeech (RNN-T test-other 32.4→20.6). The Whisper track
  (Table 1) is smaller (≤19.3%). ⚠ self-reported, different protocol, NOT
  comparable — unchanged registry rule.

## 2. Method summary (per paper sections)

- **Memory creation (§3.1):** TTS-synthesize speech for each dictionary entry
  (Coqui VITS, §4). For encoder-decoder models: teacher-force the frozen ASR on
  the synthetic speech constrained to ground truth; memory key = decoder output
  `d` "after the last cross-attention block in the decoder", value = next ground-
  truth token (§3.1). For Transducers: keys = audio-encoder state `h_t` + text-
  encoder state `g_u` from the best lattice alignment. Memory is a token-level
  **trie**; only whole-word matches are allowed (§3.1, §3.2).
- **Decoding (§3.2, Algorithm 1):** beam search (width 10 for Whisper, §4) where
  each hypothesis carries (tokens `y`, decoder state `d`, trie node `N`, score
  `s`, backoff score `s_θ`). Per step: KNN query (`K=4`, §4) among trie children
  of `N` using `d`; `P_knn(y) ∝ Σ exp(−dist(q_i, k_r))` (Eq. 1); dynamic
  `λ = 1 − min dist` on min-max-normalized unnormalized distances (Eq. 3, §4);
  interpolate `P = (1−λ)P_θ + λP_knn` for neighbor tokens, else `P_θ` (Eq. 2);
  backoff accounting: `s_θ(y+k) = s_θ(y)P_θ(k)` always; if `k ∉ N.next`, reset
  `s(y+k) = s_θ(y+k)` ("forget knn scores if incomplete trie match"); if `k ∈
  N.end` (full word), reset `s_θ = s` (Alg. 1 lines 11–17).
- **Distance/thresholds (§4):** unnormalized embedding distance, thresholds 250
  (Whisper base) / 1000 (Whisper small); "normalized distances did not perform
  as well"; FAISS index; thresholds shared across all 9 dictionary lists.
- **Results (§4, Tables 1–5):** LibriSpeech (TCPGen dictionaries: 200K rare
  words → per-utterance dynamic 1000-word lists, §4.1): Whisper base.en
  WER/E-WER 4.9/16.1→4.4/13.0 (clean), 10.2/30.9→9.6/25.7 (other); RNN-T
  3.5/13.3→3.1/9.3, 9.9/32.4→9.0/20.6 (the −36% figure). Enterprise medical
  (private) and entity-rich synthetic (public) tracks: up to 40–55% relative
  reductions (§4.2), 20/30% WER/E-WER (§4.3).
- **Ablations (§4.4, Table 6, RNN-T Location-Big WER/E-WER):** full 29.0/45.1;
  static λ 36.4/63.5; flat memory (no trie) 35.4/53.9; **no rescore at false
  trie exit 32.0/52.9**; audio-only index 53.3/43.9; text-only 115.2/99.8.
  The trie + backoff/rescoring + dynamic λ are all load-bearing.
- **Limitations (§6):** TTS mispronunciation risk for rare words; memory/
  runtime scale with dictionary size.

## 3. What faithful PRISM requires vs. what the harness provides

| Requirement | Paper | Our harness | Verdict |
|---|---|---|---|
| Retraining / gradients | none — inference-time only (§1: "without any retraining") | frozen backbones | ✓ compatible |
| TTS for dictionary entries | Coqui VITS (§4) | piper cache (VITS-based; 20,449 renderings on server; 50/50 any-voice spot check on the pool; full 4-voice pool coverage implied by the existing CAR template caches) | ✓ (engine deviation) |
| Decoder hidden states at decode steps | per-beam `d` (Alg. 1) | EN: HF `generate` greedy + LogitsProcessor; repo has a verified greedy hook pattern (`afgbias_whisper.DecoderHiddenCapture`, 1:1 aligned, transformers 5.27.1) | ⚠ greedy-only |
| **Beam-search integration** | **custom beam search, width 10 (§4), per-beam (trie node, s, s_θ) dual-score backoff + rescore at pruning (Alg. 1 lines 11–17)** | `model.generate(..., logits_processor=...)`; HF beam scorer owns cumulative scores — a LogitsProcessor **cannot** rewrite a hypothesis's cumulative `s`/`s_θ` tracks | ✗ **requires replacing `generate` with a custom beam loop** |
| Base model | Whisper **base.en / small** (512-d decoder states; thresholds 250/1000, §4) | Whisper-**large-v3** (1280-d, `afgbias_whisper.D_DEC`) | ✗ thresholds do not transfer; no transfer protocol in paper |
| ZH backbone | encoder-decoder (Whisper) or Transducer only (§1, §3.1) | FireRedASR-LLM-L = Conformer encoder + Adapter spliced into **decoder-only Qwen2-7B** (`afgbias_firered.py` architecture map): **no cross-attention decoder states exist**; not a Transducer either | ✗ **memory keys undefined — unfaithful by construction** |
| Language scope | English only (LibriSpeech, EN entity dictionaries, 45-char EN transducer vocab) | ZH track exists | ✗ no ZH validation in paper |

### EN conclusion (partial, skeleton-breaking)

The memory-construction side (TTS + teacher-forced decoder states + trie +
KNN) is mechanically compatible with the frozen backbone. But Algorithm 1's
anti-spurious-match machinery — the paper's core contribution over prior trie
biasing (§3.2: "essential to avoid worsening baseline performance") — lives in
**beam-score surgery at pruning time** (`s` vs `s_θ` reset rules), which HF
`generate` cannot express through a LogitsProcessor. A faithful EN arm therefore
requires a custom beam-search decoder (width 10), which:

1. **breaks the unified-skeleton hard clause** (proposal §6.6.5, as enforced in
   `run_v2_core.py` / `run_ws2_sota.py`: same frozen Whisper / same bias lists /
   same seeds / same anti-context / *same logits-fusion injection* / same
   `evaluate_block` metrics; only the method varies) — PRISM would change the
   decoder itself (greedy→beam-10 custom) and the injection type (additive
   logits fusion → distribution interpolation + beam rescoring);
2. introduces a **beam-width confound** vs. every greedy arm (beam search alone
   moves WER), forcing beam-10 no-memory controls for all comparison arms;
3. needs **threshold recalibration** (250/1000 are 512-d base/small values;
   large-v3 states are 1280-d; the paper gives no selection protocol);
4. has **no gate/FPR semantics** — the harness's comparison axis is calibrated
   false-accept control at target FPR; PRISM's precision device is heuristic
   (trie + backoff), so the main-table question ("who controls false accepts at
   matched recall") is not answerable for PRISM on its own terms.

### ZH conclusion (infeasible)

FireRedASR-LLM-L has no cross-attention decoder block (§3.1's encoder-decoder
key definition) and is not a Transducer (§3.1's dual-encoder key definition).
Using Qwen2 last-hidden states as keys would be a **new method**, not PRISM —
the paper never evaluates LLM-based ASR and gives no extraction/threshold
guidance for 3584-d LLM states. (The WS3 `run_v2_zh.py` Whisper-ZH mirror does
not help: same beam-search problem, plus the paper is English-only.)

### Why no greedy LogitsProcessor approximation was written

Dropping the backoff/rescore mechanism (the only piece that fits a
LogitsProcessor) keeps PRISM's *least* important component: Table 6 shows
removing "rescore at false trie exit" degrades Location-Big WER 29.0→32.0 and
E-WER 45.1→52.9, and the paper calls the accounting "essential". A
PRISM-minus-backoff arm on the existing fusion path would be a strawman — the
audit's §2.1/§2.2 rule exists precisely to forbid that. Not implemented, by
design.

## 4. Paper ambiguities any reimplementation would have to resolve

1. **Eq. 2 vs. Algorithm 1 line 12 λ-swap:** Eq. 2 interpolates
   `(1−λ)P_θ + λP_knn`, and Eq. 3 (`λ = 1 − min dist`) + §3.2 text ("increasing
   KNN weight when there is a good match") agree; Algorithm 1 line 12 instead
   writes `λP_θ(k) + (1−λ)Pknn(k)` — swapped. A faithful choice must follow
   Eq. 2/3 + text, documenting the deviation from the pseudocode.
2. **"y ∈ N" in Eq. 2:** `N` is the trie node; the interpolation support is
   presumably trie-children/neighbor tokens — notation is loose.
3. **Extraction point:** "output d after the last cross-attention block"
   (§3.1) does not map unambiguously onto HF Whisper's layer internals
   (self-attn → cross-attn → FFN per layer): cross-attn output of the last
   layer vs. final decoder hidden state must be chosen and documented.
4. **Distance function:** "model dependent" (§3.2); Whisper uses "unnormalized
   embedding-based matching" (§4) without naming the metric (L2? negative
   inner product?).
5. **Threshold selection protocol:** values given only for base/small; nothing
   for a new model/dimension.

## 5. Closest faithful adaptation (if the parent later opts in)

EN-only, disclosed as skeleton-breaking, with mandatory controls:

1. Custom Whisper beam search (width 10, §4) implementing Algorithm 1 exactly:
   per-beam (trie node, `s`, `s_θ`), Eq. 1/2/3 interpolation (resolve the
   λ-swap in favor of Eq. 2/3), word-end reset + false-trie-exit rescore.
2. Memory: per-pool-word piper TTS (document engine deviation) → frozen
   Whisper-large-v3 encoder → teacher-forced decoder run constrained to the
   word's token ids → per-token decoder states (choice per §4.3 above, cached);
   per-item tries assembled from the harness bias lists (matches the paper's
   per-utterance dynamic 1000-word dictionary protocol, §4.1).
3. Threshold/λ recalibration for 1280-d large-v3 states on the harness
   calibration splits (documented as a deviation; paper values do not transfer).
4. **Controls:** rerun `no_gate` / `always_boost` through the same custom
   beam-10 decoder (no memory) to isolate PRISM's effect from the decoder
   change; disclose that greedy arms are not operating-point-matched (same
   treatment as the WS2 LM-arm beta disclosure).
5. ZH: **none.** Do not invent an adaptation; scope any PRISM claim to EN.
6. Cost: one-time memory build (pool-size TTS + teacher-forced forwards,
   cacheable) + ~10× greedy decode cost per (arm, N, seed) + controls.

Alternative for the audit's "implement ≥1 Tier-2 faithfully" requirement
(`BASELINE_FAITHFULNESS_AUDIT.md` §2.4/§5): the audit's own suggestion —
**trie-constrained boosting** (Le et al. 2021-style word-level match on the
existing greedy fusion path, where the trie *can* be reconstructed from
`input_ids` inside a LogitsProcessor) — stays inside the skeleton and is the
more feasible Tier-2 implementation. That is a separate task; not done here.

## 6. Recommendation for the ACL submission

- Keep PRISM in the related-work/positioning layer (registry Tier entry stays;
  demotion to Tier-3 cite-only is a parent decision, noted here as open).
- Main-table scope remains the audit-rescoped coverage: {LM-weighted static
  boosting proxy, CTC-spotter-score gate, CAR-style gate, faithful AFG-Bias
  EN/ZH, controls} — no PRISM row, no "beats PRISM" claim.
- Cite PRISM with its own protocol numbers only (⚠ not comparable), per the
  registry rule.
