# WS-B OSUM backbone notes (B1.1 / B2.2) — design, deviations, results

Status: design landed 2026-12-27 ~03:40 CST; e2e results appended below
after the GPU run. Runner: `experiments/run_osum_zh.py`; tests:
`tests/unit/test_osum_zh.py`; versatility table:
`scripts/build_wsb_versatility.py` → `outputs/experiments/wsb_versatility/`.

## 1. Mission & scope

WS-B B1.1 (LLM-ASR family injection) + B2.2 (same-protocol e2e): the
frozen **OSUM** backbone (NWPU ASLP-lab, arXiv:2501.13306 — Whisper-style
encoder + Qwen2-7B LLM, multi-task ASR/SRWT/VED/SER/...) joins the
ZH versatility evidence set under the SAME gate protocol, bias lists and
metric boundary as the firered-canonical track:

* basis_id **`osum-zh-v1`** — versatility evidence ONLY. The §F F.1b ZH
  main table stays **firered-canonical** per the user's track directive
  (docs/ZH_CANONICAL_BASIS.md §3); the AFG paper's OSUM numbers
  (financial CER 10.93→2.83) are their protocol and never enter our
  tables.
* Arms: no_gate, always_boost (α=1.0 primary), car_word_gate (→
  car_style), car_utt_gate, jepa_utt_gate (→ jepa_utt), jepa_word_gate
  (→ jepa_word); N ∈ {0, 100}; seeds 20261221-22-23; inserted_zh
  e2e_pos(400)/e2e_anti(300) full subsets.

## 2. Gate protocol: delegated verbatim (zero re-implementation)

Phase-2 proved the disc/CAR gate scores are **hypothesis-free** (docs/
ZH_CANONICAL_BASIS.md §5: waveforms + bias lists + frozen verifier +
TTS CAR templates + g2p only). The runner therefore re-exports
`run_wsb_zh_firered`'s functions (identity unit-tested):
`resolve_thresholds` (cf4e191 rank-fallback rule off the Dec-23 cal
caches), `load_e2e_scores`, `injections_for` (→ `run_v2_core.
injection_lists`), `harness_refs`, `evaluate_blocks` (→
`run_afgbias_firered._harness_metrics`, the shared zh_lang boundary with
per_item export + precision + real pooled overall_cer). Bias lists:
`build_bias_lists_zh_local` (text/g2p-based → identical candidates
across backbones — B3 scope statement).

## 3. Decode basis & documented deviations (osum-zh-v1)

| knob | canonical value | OSUM released default | rationale |
|---|---|---|---|
| generation | **greedy** (num_beams=1, do_sample=False) | num_beams=4, do_sample=True, top_p 0.9, top_k 5, temp 1.0 | sampling is not a measurement basis; every track backbone decodes greedy |
| max_new_tokens | **128** | 400 | track convention (Whisper-basis parity); harness utts ≤ 6 s |
| repetition_penalty | **1.0** (env `JEPA_OSUM_REP_PENALTY`; cache-tagged) | 1.05 | 1.05 is tuned for their sampling regime; 1.0 = HF default, mirrors the whisper basis; loop guard in smoke |
| attention mask | **true padded-batch mask** (prompt ones + `_add_bos_eos` speech mask, long dtype) | all-ones mask (correct only at batch=1) | config-level fix; batch-invariance smoke-gated (B=1 vs B=chunk texts identical) |
| features | **OSUM infer_runtime recipe verbatim**: torch.stft(400/160/hann, centered) + `stft[..., :-1]` (Whisper convention → n//160 frames) + librosa.filters.mel(16000,400,80) + log10 clamp-8 + (x+4)/4 + transpose (B, T, 80) | same recipe (librosa) | librosa installed `--target ~/wsb_osum_deps` (shared .venv-gpu NEVER touched); fallback = transformers mel matrix transposed (allclose-unit-tested); WhisperFeatureExtractor rejected: version-dependent 5.x padding |
| ASR prompt | `执行语音识别任务，将音频转换为文字。` (conf/prompt_config.yaml `<TRANSCRIBE>` entry == infer_gradio TASK_PROMPT_MAPPING ASR demo default) | demo picks per-call | determinism |
| weights | parent-managed `~/models_hf/ASLP-lab--OSUM/infer.pt` (single ~16 GB full-state-dict; LLM weights included → `llm_path` supplies AutoConfig+tokenizer only; local Qwen2-7B-Instruct dir, Qwen2-family tokenizer identical) | HF hub snapshot | hub cache deprecated for this mission |
| injection | logits-domain uniform boost, `cbcb_arms.HotwordBoostProcessor` over OSUM's Qwen2-family tokenizer (ports directly; padded-lm_head width guard inherited) | — | empty-injection chunk → NO processor == first-pass; per-item zero rows neutral (unit-tested) |
| batch | **8 pinned, in the decode-cache tag** (`osum_{arm}_a{α}_rp{rep}_s{seed}_n{n}_b{batch}_{set}_rev1`) + loader-side rep/α/batch/rows mismatch enforcement | — | wsb_zh convention; within-backbone batch sensitivity measured ~0.0075 recall on FireRed |
| model load | repo config yaml read at runtime (`conf/config_llm_huawei_base-version.yaml`: input_dim 80, encoder_conf, downsample_rate 4, adapter_type gxl, speech_token_num 4097, lora r8 α32) — no transcription drift; `is_inference=True`; frozen + eval | — | — |
| torchaudio | import-surface stub (ModuleSpec-backed) when absent — llmasr_model imports it but only uses `torchaudio.load` in an unused method | real package | guardrail: no pip into .venv-gpu |

## 4. Smoke gates (before any full run)

1. **Batch invariance**: B=1 vs B=chunk texts identical (greedy + true
   mask + cumsum position ids ⇒ padded rows positionally equivalent).
2. **Non-empty decode** on real harness wavs (6448f7a discipline).
3. **Mixed-chunk neutrality**: empty-injection items == their unbiased
   decode inside a boosted batch.
4. **Loop guard**: hyp length < 2000 chars (rep 1.0 greedy sanity).
5. **Gate dry check**: thresholds resolve from the shared caches.

## 5. B3 honest scope

Bias lists are text/g2p-based → candidate sets are identical across
backbones; only the injection path differs (logits boost into each
backbone's logit space). Gate FPR/AUC/ECE columns in the versatility
table are shared by construction (one calibrated gate). If an arm shows
no gain over no_gate on OSUM (or the gate transfers poorly), that is
reported as a **boundary result**, not forced.

## 6. E2E results (GPU1, 2026-12-27; landed ~23 min decode + loads)

Source of truth: `outputs/experiments/osum_zh/osum_zh_summary.{md,json}`
(per-seed `osum_zh_results_s*__osumzh.json` carry the full meta stamp --
basis_id osum-zh-v1, gen_config, ckpt path, git head, fixes era -- and
per_item exports; decode caches: 72 files, 72/72 provenance-enforced).
Seeds 20261221-22-23, mean±std (population), N ∈ {0, 100}, 400 pos /
300 anti, batch 8, rep 1.0, greedy, max_new_tokens 128.

| N | arm | recall | anti-FA | CER | overall CER (micro) |
|---|---|---|---|---|---|
| 0 | no_gate | 0.1350±0.0000 | 0.0000±0.0000 | 0.2553±0.0000 | 0.1482±0.0000 |
| 0 | always_boost | 0.1825±0.0000 | 0.0000±0.0000 | 0.2500±0.0000 | 0.1452±0.0000 |
| 0 | car_word_gate | 0.1375±0.0000 | 0.0000±0.0000 | 0.2548±0.0000 | 0.1479±0.0000 |
| 0 | car_utt_gate | 0.1375±0.0000 | 0.0000±0.0000 | 0.2548±0.0000 | 0.1479±0.0000 |
| 0 | jepa_utt_gate | 0.1700±0.0020 | 0.0000±0.0000 | 0.2518±0.0002 | 0.1462±0.0002 |
| 0 | jepa_word_gate | 0.1400±0.0000 | 0.0000±0.0000 | 0.2549±0.0006 | 0.1480±0.0003 |
| 100 | no_gate | 0.1350±0.0000 | 0.0011±0.0016 | 0.2553±0.0000 | 0.1482±0.0000 |
| 100 | always_boost | 0.1758±0.0012 | 0.0011±0.0016 | 0.2511±0.0004 | 0.1459±0.0002 |
| 100 | car_word_gate | 0.1375±0.0000 | 0.0011±0.0016 | 0.2547±0.0001 | 0.1479±0.0000 |
| 100 | car_utt_gate | 0.1350±0.0000 | 0.0011±0.0016 | 0.2553±0.0000 | 0.1482±0.0000 |
| 100 | jepa_utt_gate | 0.1692±0.0012 | 0.0011±0.0016 | 0.2510±0.0004 | 0.1460±0.0002 |
| 100 | jepa_word_gate | 0.1533±0.0042 | 0.0011±0.0016 | 0.2543±0.0009 | 0.1476±0.0006 |

(F1 and precision columns in the summary equal recall on every row --
see the false-insert finding below.)

### Findings (all traceable to the artifacts above)

* **Baseline**: no_gate 0.1350 on OSUM vs 0.1300 FireRed (canonical)
  vs 0.3025 Whisper (WS3 secondary basis) -- consistent with the
  phase-1 root cause (backbone era/quality dominates raw recall; the
  injection DELTAS are the versatility signal).
* **Injection transfers to OSUM** (N=100 deltas over no_gate):
  always_boost +0.0408, jepa_utt_gate +0.0342, jepa_word_gate +0.0183,
  car_word_gate +0.0025, car_utt_gate +0.0000. The jepa utt gate keeps
  ~84% of the always_boost gain with anti-FA at 0.0011±0.0016 (the
  same near-zero FA the boost arms show on this backbone).
* **Boundary result (reported as-is, not forced)**: car_utt_gate @ N=100
  == no_gate (0.1350): the cf4e191 rank-fallback threshold (1.0,
  ceiling tie mass) admits nothing on OSUM's utt scores -- and the car
  utt gate is chance-level at N=100 in the shared gate report (AUC
  0.5469, gate_metrics__v2zh.json; 0.6507 at N=0), so its
  non-transfer to this backbone is consistent, not a runner artifact.
* **N=0 semantics** (shared track protocol, not an OSUM quirk):
  `build_bias_lists_zh_local` puts the true word FIRST even at
  n_bias=0, so N=0 rows for boost/gate arms are true-word-only
  variants; no_gate @ N=0 is the pure unbiased baseline (injection
  lists are unconditionally empty). Verified empirically: N=0 decode
  caches differ across arms (always_boost 28/400 items vs no_gate) and
  no_gate @ N=0 == no_gate @ N=100 (0.1350, identical decode).
* **Zero false insertions on OSUM**: precision == recall == F1 on
  every row -- injected distractors never surface in OSUM's greedy
  hyps (the backbone resists boost leakage), so the shared boundary's
  false-insert count is 0 and precision collapses onto recall. On
  FireRed the same boundary yields precision < recall for boost arms.
  This is a real backbone-versatility property (cleaner injection),
  reported as-is.
* **CER**: injection slightly IMPROVES cer (0.2553 -> 0.2510/0.2511
  for jepa_utt/always_boost @ N=100; micro overall 0.1482 ->
  0.1459/0.1460) -- boosted true words stabilize the decode.
* **Smoke gates** (pre-run, logged): B=1 vs B=8 batch-invariance
  True; mixed-chunk neutrality True; loop guard True; cf4e191
  thresholds resolve (utt rank-fallback fires, reported as-is).

Runtime note: the first eval-phase checkpoint load took ~6 min because
the parallel Kimi download evicted the page cache (disk-bound ~140MB/s);
steady-state decode ran ~40 s per (arm, N, seed) 700-utt block.

## 7. Versatility table (B2.5)

`scripts/build_wsb_versatility.py` → `outputs/experiments/wsb_versatility/
versatility_table.{md,json}`: rows = backbones {whisper-large-v3 (WS3
bilingual SECONDARY decode basis, labelled), FireRedASR-LLM-L
(firered-zh-v1 canonical), OSUM (osum-zh-v1), Kimi-Audio-7B (pending)};
columns = shared gate quality (FPR@95%TPR / AUC / ECE from
gate_metrics__v2zh.json) + per-backbone e2e recall / anti-FA / precision
/ CER per arm × N ∈ {0,100}. Separate artifact — NOT the §F main table.