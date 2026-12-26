# DVPA arm notes (`dvpa_conf_gate`) — Dynamic Vocabulary Prediction & Activation

Baseline arm for the unified-harness main table (WS2 S2.1/S2.3/S2.5).
Wired 2026-12-26. EN track; ZH track blocked (see below).

## Citation (M1-verified 2026-12-26 — the registry's old "P&A 2025" venue)

Lin, Z., Huang, K., Ren, W., Yang, L., Xie, L. (2025). "Contextualized
Automatic Speech Recognition with Dynamic Vocabulary Prediction and
Activation." *Proc. Interspeech 2025*, pp. 3174–3178.
doi:10.21437/Interspeech.2025-1785.
https://www.isca-archive.org/interspeech_2025/lin25g_interspeech.html ・
arXiv: https://arxiv.org/abs/2505.23077

"P&A" was the METHOD abbreviation (Prediction & Activation), not a venue;
it is **not** IEEE/ACM TASLP. The registry's reported numbers (−28.31% /
−23.49% rel WER; −72.04% / −75.69% phrase WER) match the abstract
verbatim. Caveat: the paper's §1 intro states 28.26% / 71.16% — an internal
inconsistency; cite the abstract / Tables 2+4. arXiv:2405.13344 is a related
earlier work, NOT the source of these numbers.

## Paper method (per paper)

- **§2.1 (trained prediction side)**: CTC ASR + bias module — Conformer
  context encoder over the bias list B → phrase embeddings E; bias-aware
  module (MHA + Transformer + Linear) → H_CA; extended output layer
  concatenates phrase-attention scores H_dv with the V-token projection →
  softmax over V+n (dynamic vocabulary = V base tokens + n phrase tokens);
  joint loss L = 0.3·L_ctc + 0.05·L_bias. §3.1: base ASR frozen, only the
  bias module optimized (Wenet toolkit, 960h LibriSpeech / 1000h
  WenetSpeech).
- **§2.2 (context label strategies)**: WR (word-by-word bias-token
  replacement) vs TA (tail addition: `<b_i>` after the phrase's subwords);
  TA adopted (better on Mandarin long phrases, Table 1).
- **§2.3 (confidence-activated decoding — the ACTIVATION mechanism)**:
  when the model predicts `[..., A, lex, ander, <b_i>, ...]`, the
  termination frame p_i is the CTC peak of `<b_i>` and the start frame is
  the j-th CTC peak before it; within the posterior probabilities over that
  span, search for the path corresponding to the phrase sequence and use
  the highest probability along this path as the confidence score.
  Threshold = `k_i * tau` (k_i = phrase length; "ensuring robust
  performance across varying contextual phrase lengths"); j searched in
  `[k_i−2, k_i+2]` to absorb insertion/deletion errors. If the max
  confidence surpasses the threshold, the identified sequence is REPLACED
  with the phrase; otherwise bias is suppressed (abstract). Ablation
  (Table 3): removing confidence activation degrades Librispeech N=100
  B-WER 9.59 → 22.88 — the activation rule is the paper's load-bearing
  inference-time contribution.

## Arm implementation (mapping to the unified harness)

Mechanism: `src/jepa_bias/integration/dyn_vocab.py` (`dvpa_*` functions;
section header carries the paper citations). Wiring: `experiments/ws2_arms.py`
(`ARMS_DVPA`, `DVPA_HYB_PATH`), `experiments/run_ws2_sota.py` (stages
`dvpa` = calibration, `dvpa_e2e` = arm execution), `experiments/ws2_build_tables.py`
(S2.1/S2.3/S2.5 rows + contrasts), `experiments/run_v2_core.py`
(`ARM_DISPLAY_NAMES`).

- **Confidence (§2.3)**: `dvpa_path_confidences` — blank-aware CTC Viterbi
  best-path log-likelihood of the phrase's FULL char sequence over the
  utterance frame posteriors (the "highest probability along this path",
  in log space). Phrase-integrity semantics preserved: the whole phrase is
  scored as one path, never per-subword (§1 critique).
- **Length-scaled threshold (§2.3)**: fire iff `P(path) > k_i·tau`,
  equivalently in log space `logconf − log(k_i) > log(tau)`
  (`dvpa_length_adjusted` / `dvpa_fire_mask`). NOTE: this is a DIFFERENT
  decision rule from `ctc_ws_gate`'s per-char mean (`logconf/k_i`) — the
  paper's k_i scaling is an additive log-space (multiplicative 1/k_i on the
  probability) penalty.
- **Calibration**: `dvpa_calibrate_log_tau` — raw-quantile of the SAME
  hybrid 21-candidate negative pool at the target FPR (DEPLOY_FPR=0.01),
  mirroring the CAR word gate / ctc_ws_gate discipline (condition
  alignment: same split, same negatives, same target FPR; only the
  statistic differs).
- **Injection**: fired phrases only, via the harness-standard sparse-mask
  logits fusion at `ALPHA_GATE_DEFAULT=4.0` (same path/magnitude as every
  other arm), `dvpa_injected_lists`.

## Deviations (documented, non-strawman scope)

- **D1 — trained bias module (§2.1–2.2) not reproduced.** The paper's
  dynamic vocabulary (V+n output) requires training the bias module on the
  target corpus; the unified harness's frozen-backbone hard clause
  (proposal §6.6.5) rules that out, and no GPU training is in scope.
  Evidence instead comes from an off-the-shelf CTC spotter
  (wav2vec2-base-960h, same source as `ctc_ws_gate`). The paper's own base
  is CTC (§3.1), so §2.3's path-confidence computation applies unchanged —
  the arm reproduces the paper's inference-time ACTIVATION mechanism.
- **D2 — j∈[k_i−2, k_i+2] span search subsumed.** The paper's spans are
  anchored at the TRAINED bias-token CTC peak; a frozen backbone has no
  bias head, so no faithful anchor exists. The global best-path Viterbi
  (max over ALL alignments) upper-bounds every span-restricted confidence,
  and CTC blanks absorb the insertion/deletion variation the j-search
  targets; the threshold is calibrated on this statistic, so the operating
  point stays FPR-controlled.
- **D3 — tau calibrated, not tuned.** The paper gives no numeric tau
  (tuned on dev). The harness calibrates log(tau) at the target FPR on the
  shared hybrid split; the paper's `k_i * tau` decision-rule FORM is
  preserved verbatim.
- **D4 — actuation via logits fusion.** The paper REPLACES the CTC subword
  run with the phrase; a frozen autoregressive backbone cannot perform CTC
  label replacement, so activation is expressed through the harness's
  unified injection path (same as all arms). The span-boost functions in
  `dyn_vocab.py` remain the CTC-base actuation analogue (§4.3 path b).

## Claim scope (MANDATORY per audit discipline)

The paper's reported numbers are THEIR protocol (trained bias module +
their Wenet base + their bias lists) and are NOT comparable to harness
numbers (registry carries the ⚠ marker). No "beats DVPA" claim; the arm
is a DVPA-INSPIRED activation-rule representative under the unified
protocol, exactly as `ctc_ws_gate` is a CTC-WS-inspired representative.

## Run commands (EN; GPU1; parent orchestrates)

Prereq: `--stage ctccal` artifact exists (dvpa reuses its blank_id).

```bash
cd ~/JEPA-Bias
# 1) calibration (hybrid split -> dvpa_hybrid.json; sanity gates included)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws2_sota.py --stage dvpa
# 2) e2e arm runs, ONE seed per process (parallel-safe; x3 seeds)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws2_sota.py --stage dvpa_e2e --seeds 20261221 --n-sweep 0 100 500 1000 2000
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws2_sota.py --stage dvpa_e2e --seeds 20261222 --n-sweep 0 100 500 1000 2000
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws2_sota.py --stage dvpa_e2e --seeds 20261223 --n-sweep 0 100 500 1000 2000
# 3) tables (S2.1/S2.3/S2.5 + significance; dvpa rows/contrasts included)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_ws2_sota.py --stage analyze
```

## ZH track: BLOCKED on asset (not on code)

The mechanism needs Mandarin CTC frame posteriors. Server inventory has
none: `models/wav2vec2-base-960h` (EN), `models/whisper-large-v3` (AR, no
CTC head), `/data/apoman/models/FireRedASR-LLM-L` (LLM decoder, no CTC
head; the local fireredasr package supports only asr_type aed/llm). The
`dvpa_*` mechanism functions are backbone-agnostic (numpy logp + char-id
rows), so ZH wiring = provision a zh CTC spotter (parent infra decision,
e.g. a WeNet/Paraformer CTC or FireRedASR-ACD-class model if weights are
released) + zh plumbing per `run_v2_zh.py` conventions (zh bias lists,
zh eval path, CER metrics). Paper's ZH protocol for reference (§3.5):
WenetSpeech test person/place/organization subsets, 298 HanLP entities
(freq 5–700), CER/U-CER/B-CER.

## Expected numbers (PREDICTIONS from the ctc_ws_gate precedent — NOT measurements)

`ctc_ws_gate` (same spotter, fusion, calibration split; seed 20261221,
server results): recall 0.17–0.21, F1 0.15–0.19, anti_fa 0.00–0.02,
b_wer 0.80–0.83, overall_wer 0.17–0.23 for N ∈ {100..2000}. DVPA shares
the evidence source; only the decision statistic differs → expect the same
weak-signal regime: recall ~0.10–0.25, anti_fa ~0.00–0.05 (FPR-controlled
at 1% on the calibration split; the e2e anti set is a different
distribution), F1 ~0.10–0.20. Gate-level: pooled query-vs-distractor AUC
expected weak (~0.50–0.66, as recorded for ctc on this benchmark);
per-row spoken-vs-random control ≥ 0.65 (sanity gate; ctc precedent 0.816).
N=0 → empty injection → should match the no_gate baseline. The paper's
−28.31% WER is NOT expected to be reproducible here (D1: trained module +
their base + their protocol).
