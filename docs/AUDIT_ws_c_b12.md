# AUDIT — WS-C + B1.2 wave (Agent D): source-code-level validity audit

Date: 2026-12-28 · Auditor: read-only, local mirror + server artifacts
Pinned HEAD (local): `0978972d1734e6f57c5254b8b1444dafec638703`
Server HEAD at audit time: `a083638` (one commit behind local; artifacts
under `outputs/` are gitignored and were read, not modified).
Scope: conformal (C3.4), trie_boost (C2.2), AED dyn_vocab wiring (B1.2),
zh CTC/LM parity (C2.4), LM β (C2.1), CTC faithful variant (C2.3),
registry hygiene (C2.5). No source edits, no commits, no GPU use.
Recomputation: local `.venv` probes (conformal math, MC), server artifact
reads (`conformal_threshold/`, `ws2/lm_beta_en/`, `ws2/trie_boost/`,
`ws2/zh_ctc/`, `ws2/ctc_firstpass/`, `ws2/zh_lm/`, `wsb_aed/`), 26 unit
tests passed locally (`test_conformal_threshold.py` + `test_trie_boost.py`).

Brief-file discrepancy (not a code defect): `experiments/build_warmup_registry.py`
and `configs/warmup_registry.yaml` do not exist in either tree; C2.5 was
implemented entirely in `src/jepa_bias/benchmarks/registry.py`.

## 1. Claims table

| # | Claim | Source | Artifact | Recomputed | Verdict | Severity |
|---|---|---|---|---|---|---|
| 1a | Harness rank overshoot replicated EXACT +0.0125 (v2zh) / +0.025 (wsdS1) | `run_conformal_threshold.py:216-244` | `conformal_threshold/summary.md` | Matches artifact exactly (tie mass 0.0225/0.035, thr 1.0) | **Valid** | — |
| 1b | Atomless logit crossfit FPR 0.0083–0.0093 ≤ 0.01 | `conformal_threshold.py:161-236` | family aggregates, disc_logit | Recomputed math: binomial CDF exact (err ≤4e-19); MC FA mean = k/(m+1) (0.00988 vs 0.009975 claimed) | **Valid** (aggregate/mean over tags; per-tag pooled values also ≤0.01 in production table) | — |
| 1c | Prob-space rank overshoot +0.21/+0.24 | same | half-split 0.2179/0.2488; crossfit 0.2208/0.2533 | Matches | **Valid** | — |
| 1d | LTT conservative (0.0033–0.0045) | `conformal_threshold.py:239-315` | family aggregates | p-value = P(Bin(m,α)≤k_t) valid (maximized at R=α); Bonferroni variant inert as documented | **Valid**; fixed-sequence ordering doc imprecise (F3) | MINOR |
| 1e | Cross-TTS stress 5× drift on EN p1 | `run_conformal_threshold.py:296-340` | 0.0294 vs 0.0058 (5.05×) | Matches | **Valid**; exchangeability caveat correctly reported | — |
| 1f | Citations LTT=2110.01052, CRC=2208.02814 | module docstring | — | Verified online (arXiv metadata + Annals/ICLR): authors/titles match | **Valid** | — |
| 2a | zh CTC spotter acquired; char-level CJK 3439/3503 | `run_ws2_zh_ctc.py:1-11` | server `vocab.json` | Counted directly: 3503 keys, 3439 containing CJK | **Valid** | — |
| 2b | N=100 ctc 0.4475/FA 0.0, dvpa 0.43/0.0 vs always_boost 0.47/0.0033 | `run_ws2_zh_ctc.py:313-427` | `zh_ctc/summary.md` (04:11) | Matches artifact; single forward pass confirmed in `_score_item` (one `model(**inputs)`, both stats from same logp) | **Valid** | — |
| 2c | zh LM β=4 interior | `run_ws2_zh_lm.py` | `zh_lm/summary.md` | Grid 1–32, criterion max at 4, `grid boundary: False` | **Valid** (single-seed 60/60 subset, no CI — F7) | MINOR |
| 3a | FireRedASR-AED-L acquired (4.68GB) | `run_wsb_aed_zh.py:6-11` | `wsb_aed/summary.md` | Acquisition script + smoke in commit; size not re-verified on server (not re-downloaded) | **Plausible, not re-verified** | MINOR |
| 3b | `tgt_word_prj` forward-hook fusion, no third-party edits | `run_wsb_aed_zh.py:102-137` | — | Verified against server FireRedASR source: `tgt_word_prj` called exactly once per step on `dec_output[:, -1]` (shape (batch·B, V)), `softmax_smoothing=1.0`; beam=1 ⇒ rows align 1:1 with bias matrix; hook removed in `finally` | **Valid** | — |
| 3c | zh N=100 gated 0.315/0.0 vs always 0.3725/0.0033 vs no_gate 0.265/0.0 | `run_wsb_aed_zh.py:236-284` | `wsb_aed/summary.md` | Matches artifact | **Valid** (overall CER worsens 0.1455→0.1576 — recall/FA claim only; see F8) | MINOR |
| 3d | Span-boost remains CTC-base (scoping) | docstring + `dyn_vocab.py:1-10` | — | AED path uses logits fusion, not `boost_spans` — correctly scoped | **Valid** | — |
| 4a | β=4 selected, not at boundary (C1.3 resolved) | `run_ws2_lm_beta.py:95-162` | `select.json` | Grid 1–32, criterion 0.25 at β=4 (vs 0.2144 at 8), `selected_at_grid_boundary: false` | **Valid** (single seed 31, 60/60 — F7) | MINOR |
| 4b | Magnitude-match β=4 N=0 recall 0.3375 = always_boost exactly | `run_ws2_lm_beta.py:165-252` | `full.json` + `v2_results` | Matches numerically | **Valid at N=0 only** — trivially identical: single-word list ⇒ LM rel-weight = 1.0 (`ws2_arms.py:362-382`), so β=α=4. At N>0 effective magnitude is β·w ≤ 4 vs uniform α=4: only the *maximum* is matched (F4) | MAJOR (interpretation) |
| 4c | Tradeoff: β=8 +recall, FA 0→0.07 | `full.json` | N=2000: β=4 0.19/0.0 vs β=8 0.26/0.07 | Matches, but the FA rise is an N×β interaction (at N=100 β=8 FA=0.0) | **Valid with N-dependence** | MINOR |
| 5 | Trie NULL on FA-suppression: β=12 0.42/0.1033 vs unconstrained 0.405/0.0867; b_wer identical 2.07; uniform recovers recall 0.325 vs 0.2375 | `trie_boost.py` + `run_ws2_trie_boost.py` | `trie_boost/summary.md`, `lm_beta_en/full.json` | All numbers match artifacts; ΔFA = 5/300 anti items (noise). Logic probe: entry unconditional, continuation tail-gated — decode-time constraint confirmed, not score-time | **Valid** (NULL correctly reported) | — |
| 6 | Faithful conjunctive: recall 0.05–0.084, gate FA 0.02–0.32 → 0–0.04; decode-FA already 0 → promotion not justified | `run_ctc_firstpass.py` | `ctc_firstpass/summary.md` | Deploy-threshold table matches exactly (all 12 cells). Gate-level only, no decode — correctly scoped | **Valid**; sweep table thresholds are in-sample (F5) | MINOR |
| 7 | Registry: X-LANCE Tier-1→Tier-3; Le-2021 note fixed; DVPA lin25g re-verified | `registry.py:256-328` | commit 27cbcb6 | `tier=3` set; Le note cites fbai-speech assets-only; DVPA URL/doi/pp match dyn_vocab header | **Valid** (cosmetic: entry still under "Tier 1" section comment; D1–D4 vs D1–D3+unnamed — F9) | MINOR |

## 2. Code findings

**F1 — MAJOR — `crc_monotone_select` is not CRC.** `conformal_threshold.py:318-360`
selects `min{j : risk_hat(j) ≤ α}` — the plain empirical (strict) rule, with
no conformal correction (no `ceil((n+1)(1-α))` offset / quantile inflation).
Probe: true risk 0.02, α=0.01, n=20 ⇒ feasible 67.5% of draws. CRC's
guarantee is `E[R(λ̂)] ≤ α + O(1/n)`; empirical-risk ≤ α does not imply it.
Contained: the function is unused by `run_conformal_threshold.py` (only its
own tests call it) and no headline number depends on it. Remedy: either
implement the CRC offset (`λ̂ = min{j : risk_hat ≤ α − 1/(n+1)}` form per
Angelopoulos et al. 2208.02814) or rename to `empirical_risk_select` and
drop the CRC guarantee language. The module docstring claim "general CRC
monotone-loss selector" (lines 318–327) must go with it.

**F2 — MAJOR — zh CTC blank validation is non-identifiable.**
`run_ws2_zh_ctc.py:188-214`: blank-scan CER is identical for candidates
0/1/2 (0.3679 in `cal.json`; 0.7925 in the stale `summary.md`) because the
argmax stream essentially never emits `<s>`/`</s>`. `blank_id=0` is thus
convention (`resolve_blank_id` <pad> preference), not evidence. Conclusion
survives via control AUC 0.7409 ≥ 0.65 and e2e gains, but the doc's
"load-bearing validation" framing overstates the scan. Remedy: state plainly
that blank identity is untested and rely on AUC/e2e; also regenerate
`summary.md` from the current `cal.json` (stale artifact — thresholds do
match, scan CER does not).

**F3 — MINOR — LTT fixed-sequence ordering described backwards.**
`conformal_threshold.py:249-256` says the "ascending scan IS the
fixed-sequence procedure". The selected set `{t : p(t) ≤ δ}` is an upper
set; it equals the valid fixed-sequence outcome when hypotheses are tested
in *descending* t (test easiest first, stop at first failure), not
ascending. The selection itself is correct; only the justification is
mis-stated. Remedy: one-sentence correction.

**F4 — MAJOR (interpretation) — "magnitude-match" is max-matched only.**
`run_ws2_lm_beta.py` docstring (lines 14–23) claims β=4 = α for all arms.
But LM arms inject `β·w(word)` with `w ∈ [0.05, 1]` (`ws2_arms.py:362-382`,
`whisper_asr.py:179`), while gated/always_boost inject uniform α=4. At N=0
the single-word list forces w=1, so the 0.3375 equality is arithmetically
forced, not evidence of a resolved artifact in the general case. Remedy:
phrase as "maximum-magnitude-matched (β_max = α)"; report mean effective
magnitude per N if comparing to uniform arms.

**F5 — MINOR — C2.3 sweep thresholds are in-sample.**
`run_ctc_firstpass.py:274-297` derives sweep thresholds from quantiles of
the *eval* anti pool, then reports FA on the same pool — optimistic by
construction. The deploy-threshold table (from `ctc_hybrid.json`) is honest
and is what the headline rests on. Remedy: label the sweep "in-sample
tradeoff illustration".

**F6 — MINOR — `mc_conformal_coverage`'s `within_bound_frac` is misleading.**
`conformal_threshold.py:454-521`: with m_cal=400, α=0.01, tie_frac=0 the
probe gives `fa_rate_mean=0.0102` (correct) but `within_bound_frac=0.66`
— per-replicate test-set sampling noise puts ~⅓ of replicates above the
(k+1)/(m+1) bound even though E[FA]=k/(m+1) (verified: 0.00988 vs 0.009975
claimed). The diagnostic conflates a mean guarantee with per-replicate
rates. Remedy: rename/report as fraction of replicates whose *observed*
rate (not the bound) is within sampling error, or drop it.

**F7 — MINOR — β selection is single-seed, small-subset, uncorrected.**
Both EN (`run_ws2_lm_beta.py:60, SELECT_SEED=31`) and zh selections use
one 60-pos/60-anti subset with no seed replication or multiplicity
consideration across 8 grid points. β=4 is interior, but the margin over
β=8 (0.25 vs 0.2144) is within plausible subset noise. Remedy: replicate
selection on 2–3 seeds before paper use; keep "interior" claim, soften
"selected" to "selected on this subset".

**F8 — MINOR — AED gated arm trades CER for recall.**
`wsb_aed/summary.md`: gated recall 0.315 > no_gate 0.265, FA 0.0, but
overall CER 0.1576 vs 0.1455 and u_cer 0.2025 vs 0.174. The claim as
stated (recall/FA) is accurate; any "injection works" wording should carry
the quality cost. Also `_aed_decode` hardcodes `.cuda()` (line 113) —
server-only, not a validity issue.

**F9 — MINOR — docstring/registry cosmetics.**
(a) `conformal_threshold.py:59-60` says threshold = "the largest candidate
t with #{neg≥t} ≤ k"; code (line 225) correctly picks the *smallest*
feasible (max-TPR) candidate. (b) `registry.py:247` still heads the
section "Tier 1: rerun" while X-LANCE now has `tier=3` (line 256).
(c) Registry DVPA note says deviations D1–D4; `dyn_vocab.py:125-171`
numbers them D1–D3 with the actuation deviation unnumbered. None affect
numbers.

**Checked and clean:** conformal rank bound k/(m+1) (recomputed, exact);
binomial CDF; crossfit/half-split disjointness (in-sample harness replication
explicitly labelled, `run_conformal_threshold.py:238-240`); disc_logit is
the real `disc_head` output, disc_prob its float32 sigmoid
(`train_verifier.py:392-394`, `scoring.py:324-326`) — no prob→logit
reconstruction; trie entry/continuation semantics and processor state
machine (probe + 8 tests); zh CTC single forward pass + OOV flooring
(`_score_item`, `_word_char_ids` blank-id fallback guarded by floor);
CTC faithful conjunctive definition (`ctc and fp_fuzzy`) and index-0
sanity (400/400, 250/250, …).

## 3. Headline verdicts

- **Conformal backing validity: VALID.** Rank/conformal/LTT math recomputed
  and artifact numbers reproduced; logit-space resolution is real (stored
  logits, not a transform of probs); crossfit FPR ≤ 0.01 at target 0.01;
  exchangeability failure under cross-TTS drift (5.05×) is measured and
  disclosed, not hidden. Caveats: CRC helper is not CRC (F1, unused);
  control at FPR 0.01 comes with TPR ≈ 0.02–0.03 on word-level gate2 —
  a usefulness limitation of the gate, not of the threshold rules.
- **AED injection validity: VALID.** Hook is on the sole, last-position
  `tgt_word_prj` call, beam=1 row-aligned, removed after each batch, no
  third-party edits. Numbers match; CER cost disclosed above (F8).
- **zh parity validity: VALID.** Spotter vocab verified (3439/3503 CJK);
  single-forward-pass CTC+DVPA wiring and hybrid calibration mirror EN;
  zh LM β=4 interior; zh CTC recalls (0.4475/0.43) are honestly below
  always_boost (0.47) at N=100. Blank identity unvalidated (F2).
- **LM β / trie / CTC-faithful validity: VALID as measured negatives/
  interiors, with one interpretation fix.** β=4 interior on both tracks;
  trie β=12 FA-suppression NULL is real (Δ = 5 anti items; b_wer
  identical 2.07); faithful conjunctive gate-FA suppression is real but
  recall collapses to 0.05–0.084 and decode-FA was already 0 — promotion
  correctly rejected. "Magnitude-match" must be read as max-magnitude
  (F4); the N=0 equality is forced by w=1.

## 4. Fix list (priority order)

1. `crc_monotone_select`: implement CRC offset or rename + remove guarantee
   claims (F1, MAJOR, contained).
2. Reword magnitude-match as max-magnitude; add mean effective magnitude
   (F4, MAJOR interpretation).
3. Regenerate `ws2/zh_ctc/summary.md` from current `cal.json`; downgrade
   blank-scan to "unidentifiable" (F2).
4. Label C2.3 sweep thresholds in-sample (F5); replicate β selection on
   ≥2 seeds (F7).
5. Docs: LTT descending fixed-sequence (F3); conformal "smallest feasible"
   (F9a); `mc_conformal_coverage` within_bound_frac semantics (F6);
   registry Tier-1 header + D1–D4 numbering (F9b/c).
