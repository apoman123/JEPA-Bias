# AUDIT — Consolidated source-code validity audit (2026-12-28)

**Auditors**: 5 parallel read-only subagents (deleg_2d15c90e), pinned HEAD `0978972`
(local mirror) / `a083638` (server, artifacts). Per-workstream detail in:
`docs/AUDIT_core_gate.md`, `docs/AUDIT_ws_d_scaling.md`,
`docs/AUDIT_ws_d_representation.md`, `docs/AUDIT_ws_d_followups.md`,
`docs/AUDIT_ws_c_b12.md`. Method: scientific-critical-thinking appraisal workflow
(fix question/unit → extract evidence → design/analysis assessment → traceable
critique). Recomputation from saved artifacts (CPU); no source edits during audit.

## 0. Overall verdict

**NO BLOCKERs in any workstream.** Every headline conclusion survives — but
**15 MAJORs** need fixes or disclosure corrections before paper content
selection. The paper/report claims that most need correction are listed in
§3. Fix wave proposed in §4 (Tier 1 = doc-only + cheap code fixes, no re-runs;
Tier 2 = re-runs needed; Tier 3 = disclose-only).

## 1. Per-workstream verdicts

| Workstream | Audit doc | BLOCKER | MAJOR | MINOR | Headline verdict |
|---|---|---|---|---|---|
| Core gate + WS-A/WS-B harness | AUDIT_core_gate.md | 0 | 9 (F-1..F-5, F-7 + ZH 0.761 + EN rank-fallback + random-init scope) | 4 | Gate-2 residual FAILS (honestly reported); disc head works vs absent only (present-vs-nm = chance); utterance gate works N≤500, inert at EN N=1000/word-level (saturation, not discrimination, AUC 0.9819). Data discipline sound. |
| WS-D scaling (Agent A) | AUDIT_ws_d_scaling.md | 0 | 2 (F1 untagged caches poison 4/6 L-cell gates; F2 pretrain VRAM unverifiable) | 5 | PLATEAU→HOLDS valid, **single-seed only** (item-level gate2 flat; flip rests on one n100 cell). Init interaction valid as measured (all within 3-seed bands; confounded with pretrain exposure). Pretrains valid on steps/time/anchor. |
| WS-D representation (Agent B) | AUDIT_ws_d_representation.md | 0 | 7 (F1 win_L4 mislabel, F3 voice_gen not transfer, F4 speaker-holdout trains on holdout, F6 e_h joint occlusion/mass, F7 anchor precision, F8 ED-sweep verdict, F9 SNR proxy) | 3 | Captured/leaked taxonomy VALID; attribution core valid (z_W-necessary; joint e_h untested; ZH combined e_h mass 0.18 not ≤0.12); scaling×taxonomy directionally valid (random-split decodability, not transfer); ModeB boundary valid at S — M/L "below chance" is a layer-4 probe artifact that also occurs at S. |
| WS-D follow-ups (Agent C) | AUDIT_ws_d_followups.md | 0 | 0 | 11 | **Cleanest wave.** All 8 claims confirmed; diffuse-nuisance diagnosis valid; hard-nm negative valid; s==0 discovery valid (most robust finding). Issues are in-sample looseness only. |
| WS-C + B1.2 (Agent D) | AUDIT_ws_c_b12.md | 0 | 3 (F1 crc_monotone_select is not CRC (unused); F4 magnitude-match = max-only; F2 zh CTC blank unidentifiable) | 8 | Conformal VALID (logit space); AED injection VALID (forward-hook, no third-party edits); zh parity VALID (blank identity unvalidated); LM β/trie/CTC-faithful VALID as measured negatives/interiors. |

## 2. Claims that recompute exactly (spot-checked across all 5 audits)

- Param table: ZH active 3.62/15.3/87.3M, encoder 1.27/7.28/57.07M, L total 116.63M; pin wiring real.
- ZH ladder disc 0.7644/0.7646/0.7645 (Δ+0.0001), EN Δ+0.0005; init +0.0034/+0.0015/−0.0037; M/L pretrain steps/batch/total_seconds/anchor (79.4 min/0.969; 51.8 min/0.984).
- Harness L-cell jepa_utt_n100 0.9935/0.0350/0.0272 (fresh tag-keyed scoring, all rc=0); S-cell 0.9709/0.1050/0.0531; baseline 0.9749/0.1125/0.0466.
- EN disc 0.7440 (logit) / 0.7449 (prob), s 0.5462, contrast 0.5012/0.4956; disc head assembly exact (MLP over [z_W_pooled, e_h_pos, e_h_nm, diff]).
- Probe taxonomy numbers (word 0.82–0.85 EN, phoneme 0.71–0.75, presence 0.73–0.77, backend ≤0.92, speaker 0.78–0.86, seg 0.95–0.98, noise-proxy ρ 0.87–0.95), attribution rebuild ≤6e-6, z_W occlusion → 0.500.
- All 8 follow-up claims (projection/GRL/contrast/hard-nm/voicecal/mid-layer/s==0/skip-fix).
- Conformal: binomial CDF exact, MC FA mean = k/(m+1), crossfit FPR 0.0083–0.0093, prob-space overshoot +0.21/+0.24, citations verified online (LTT 2110.01052, CRC 2208.02814).
- AED hook verified against server FireRedASR source (tgt_word_prj once/step, beam=1, finally-removed); zh CTC vocab 3439/3503 CJK counted directly.

## 3. MAJOR issues requiring action (grouped by impact)

### 3.1 Metric / protocol integrity (fix code or regenerate)
1. **Batch-composition-dependent window truncation** (core F-1, train_verifier.py:289-300) — every span cut to batch min; scores depend on batchmates; headline AUCs reproducible only with exact batching. Also F2 in representation audit (win_L4 ≠ disc z_W even at S for the same reason).
2. **CalibratedGate.fit silently returns infeasible threshold** (core F-2, calibrator.py:243-251) — EN calibration half 7.7% FPR at 1% target. Related: EN `run_v2_core.py` has no rank fallback (sentinel max+1, arm inert at N=1000).
3. **Stored EN Gate-2 calibration block not reproducible** (core F-3) — iso ECE stored 0.0974 vs recomputed 0.0485; gate FPR 0.987 vs 0.0764. Stale artifact.
4. **Early stop / val≠test / checkpoint selection claims are FALSE** (core F-4) — no early stopping; final-step checkpoint only; monitor evaluates on a gate-set subset (test set).
5. **Untagged caches poison 4/6 gates in gate_metrics__wsdL1.json** (scaling F1) — jepa_word/car_word/jepa_utt_n0/car_utt_n0 are byte-identical to wsdS1. Only jepa_utt_n100 is genuinely L (verdict reads only n100 — HOLDS survives).
6. **Random 50/50 probe splits share segments/texts/voices** (representation F10) — presence/seg/bg-word inflation unquantified (permutation nulls control chance, not grouping).
7. **Speaker-holdout probe trains on the holdout voice** (representation F4) + voice_gen_delta is not a transfer test (F3) — "generalization" wording unsupported.
8. **win_L4/utt_L4/ctx_L4 hardcoded layer names** (representation F1) — not final layer for M/L; all M/L ED/word/phoneme numbers are layer-4 readouts, not final-layer.
9. **ZH CTC blank identity unidentifiable** (ws_c F2) — blank-scan CER identical for 0/1/2; conclusion survives via AUC 0.7409; summary.md stale vs cal.json.
10. **Pretrain VRAM numbers narrative-only** (scaling F2) — pretrain_encoder.py records no peak VRAM; b1024 OOM projection never probed.

### 3.2 Wording / framing corrections (doc-only, no re-runs)
11. **"Precision 0.981–0.992" is AUC** (core F-7) — mislabeled in proposal/plan/progress docs.
12. **ZH disc AUC 0.761 ambiguous source** (core 1b) — 0.7637 = default harness checkpoint (verifier_zh_p1); 0.7615 = a different ladder run.
13. **Disc head "z_W-only" → "z_W-necessary; e_h individually inert"** (representation F6) — joint e_h occlusion untested; ZH combined e_h mass 0.179 not ≤0.12.
14. **"Compute-matched" → param-scaled compute-proxy** (scaling F4) — M/L see 1/4.6, 1/27 of S's samples; notes §9 discloses exposure asymmetry.
15. **"Magnitude-match" → max-magnitude only** (ws_c F4) — N=0 equality forced (w=1); LM injects β·w ≤ 4 vs uniform α=4.
16. **"SNR" → noise-floor (mel-statistic) proxy decodability** (representation F9).
17. **M/L ed-1 "below chance, train 1.0" is a layer-4 probe artifact that also occurs at S** (representation 6a/F11) — M/L-specific framing wrong.
18. **ED-sweep H-ign verdict flawed** (representation F8) — |s| grows 0.47→1.21 with ED; only signed-mean flat.
19. **Anchor inertness ±0.001 is a 3-single-run range, no k64 retrain control** (representation F7) — conclusion (no effect ≥~0.01) survives; precision claim does not.
20. **crc_monotone_select is not CRC** (ws_c F1) — plain empirical rule, unused by runner; rename or implement CRC offset.
21. **Random-init claim scope** (core 3a) — p1 runs only; pre960h arms load pretrained encoders.
22. **LTT fixed-sequence ordering described backwards** (ws_c F3); **conformal "smallest feasible" docstring** (ws_c F9a); **C2.3 sweep thresholds in-sample** (ws_c F5); **registry files don't exist** — C2.5 was registry.py only (ws_c note).

### 3.3 Honest caveats already in artifacts (no action, keep disclosed)
- HOLDS via harness branch is single-seed (n=1) — 3-seed replication recommended before productizing.
- Item-level gate2 flat (disc Δ+0.0001) — gain is utterance-aggregated gating/calibration.
- ZH disc logit 0.7637 vs prob 0.7562 (saturation) — state the space when quoting.
- n0/word/car gates identical across checkpoints (flagged, mechanism not investigated).
- Harness L-cell replication costs 4h17m; L pretrain b1024 OOM boundary.
- Conformal: exchangeability binding under cross-TTS drift (5×); stored prob artifacts censored (logits wiring deferred).

## 4. Fix list (prioritized, tiered)

### Tier 1 — doc-only + cheap code fixes, no re-runs (recommended now)
1. Rename "precision 0.981–0.992" → "AUC" everywhere (proposal/plan/progress).
2. ZH disc AUC: quote 0.7637 (default harness) / 0.7562 (prob) / 0.7615 (ladder) labelled by source.
3. "z_W-only" → "z_W-necessary; e_h individually inert"; ZH combined e_h mass 0.18.
4. "compute-matched" → "param-scaled (compute-proxy)" + exposure qualifier.
5. "magnitude-match" → "max-magnitude-matched"; report mean effective magnitude.
6. "speaker-holdout"/"voice-generalization" → "holdout-voice label decodability" / remove generalization language; "SNR" → "noise-floor proxy".
7. Withdraw early-stop/val≠test/checkpoint-selection claims (use final checkpoint openly) or document as monitor-only.
8. Scope random-init claim to p1 runs; label pre960h arms encoder-pretrained.
9. crc_monotone_select: rename to empirical_risk_select (or implement CRC offset) + remove CRC guarantee language; fix LTT ordering doc; conformal "smallest feasible" docstring.
10. d1probe_ed2_delta: source from artifact or mark uncomputed in wsd_analyze.py.
11. CalibratedGate.fit: return infeasibility flag; EN run_v2_core: port ZH rank fallback (or mark N=1000 rows explicitly inert).
12. Regenerate EN Gate-2 calibration block from stored npz + re-verify every number; add regeneration check.
13. Pretrain VRAM: log peak VRAM into history.json going forward; relabel b1024 claim as "projected" (or probe once).
14. Anchor inertness precision: state ±0.001 is a 3-run range, no k64 control.
15. M/L ed-1 framing correction (also at S; probe artifact); ED-sweep H-ign verdict: drop binary, report |s|/AUC vs ED.

### Tier 2 — re-runs needed (decision required)
16. Final-layer parameterization for win_L4/utt_L4/ctx_L4 + re-run M/L batteries (ED/word/phoneme final-layer counterparts).
17. True voice-transfer probes (train ~cross → test cross) + seg-grouped split sensitivity for presence/seg/bg-word.
18. Joint e_h-block occlusion test.
19. Anchor replication ≥3 seeds + same-session k64 control.
20. Re-score wsdL1 word/N=0 gates with tag-keyed caches (--no-cache) and diff all six gates.
21. Window truncation fix (per-item windows / padding) — would require re-scoring gate sets (changes headline AUCs slightly); decide whether to fix + re-issue or document batching as protocol.

### Tier 3 — disclose-only / optional
- Harness-level logits wiring for exact conformal control (deferred; logit-space backing already demonstrated).
- L pretrain b1024 probe (expected OOM — confirms boundary).
- L-cell 3-seed harness replication (4h17m per seed — the single-seed caveat's only full fix).
- zh CTC summary.md regeneration from cal.json (doc fix, in Tier 1 if bundled).

## 5. Audit limitations
- Edith's §H/§I builder delta (+741 lines, server dirty at audit time) was audited at local pinned HEAD `0978972`; the §H/§I delta itself is not yet audited — re-check after the final report round lands.
- `scripts/unify_zh_numbers.py` (ZH §F fragment builder) was not audited (core F-9).
- `experiments/run_osum_zh.py` / `run_kimi_zh.py` full e2e code paths were not re-executed (notes + artifact presence only).
- Probe code was not re-run (400-epoch batteries, unseeded torch init) — representation numbers recomputed from saved JSON artifacts only.
- Citations for LTT/CRC were verified online by the ws_c auditor; other citations not re-verified.
- Follow-ups retraining arms audited by code inspection + artifact consistency, not by re-running GPU training.
