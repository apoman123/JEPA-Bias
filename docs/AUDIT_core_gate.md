# AUDIT — CORE gate + WS-A/WS-B harness validity (read-only)

Date: 2026-12-28. Auditor: subagent (read-only; only this file written, in the local mirror).

## 1. Scope + pinned versions

| Item | Pinned |
|---|---|
| Local mirror HEAD (audited source) | `0978972d1734e6f57c5254b8b1444dafec638703` ("feat(report): final update round …") |
| Server HEAD (artifacts) | `a083638b0f0ce5e19d6f15d7e038f7c6ac8e5b95` (one commit behind local) |
| Server working tree | **dirty**: `docs/REPORT_V2_FINAL.html`, `scripts/ws6_build_final_report.py` modified (+741 lines uncommitted at audit time). §F/§G audited at the **local pinned commit**; server builder delta must be re-checked before citing the server HTML. |
| GPU | GPU1 idle (2 MiB used); GPU0 29 GiB (Edith) — not touched. All recomputation was CPU, from saved `npz`/`json` on the server via a scratch probe script (run with the server `.venv-gpu` python; no server-repo writes; probe deleted from `/tmp` after). |
| Recompute harness | Independent AUC (Mann–Whitney, average ranks), FPR@95TPR (min over unique thresholds, `>=`), separation, and an exact re-run of `calibrate_and_report`'s half-split (seed 7) using repo code. |

Files read in full or targeted: `src/jepa_bias/training/train_verifier.py`, `src/jepa_bias/models/{encoder,predictor,text_tower,calibrator}.py`, `src/jepa_bias/eval/verifier_eval.py`, `src/jepa_bias/training/{masking,losses}.py`, `src/jepa_bias/integration/logits_fusion.py`, `experiments/{scoring,common,train_verifier_exp,train_verifier_zh,run_v2_core,run_v2_zh,run_pivot_e2e,pivot_protocol,build_experiment_data,build_experiment_data_zh}.py`, `scripts/{ws6_build_final_report,final_v23_fill_headline}.py`, `docs/WSB_{OSUM,KIMI}_NOTES.md`. `experiments/run_osum_zh.py` / `run_kimi_zh.py` audited via the notes + artifact presence (full e2e code paths not re-executed; see §6).

Severity: **BLOCKER** = headline conclusion invalid; **MAJOR** = number wrong / protocol violated, conclusion survives; **MINOR** = cosmetic/doc mismatch.

## 2. Claims table

| # | Claim | Source | Artifact | Recomputed | Verdict | Severity |
|---|---|---|---|---|---|---|
| 1a | EN disc p-vs-rest AUC 0.744–0.745 | gate2 `modeb` | `verifier_p1_improved/gate2_scores.npz` | disc_logit **0.7440**; `ws4_gate_960h_s20261222` 0.7455 | OK (range spans two runs; identify which) | MINOR |
| 1b | ZH disc p-vs-rest AUC 0.761 | (task / scaling notes) | `verifier_zh_p1` = **0.7637**; `verifier_scale_zh_l__patch1` = 0.7615 | 0.7637 (default zh checkpoint used by `run_v2_zh`) | **Ambiguous source** — 0.761 is a different run than the harness default | MAJOR (traceability) |
| 1c | s (Mode B) p-vs-rest 0.5462 | gate2 `verifier.auc` | same npz | **0.5462** | OK | — |
| 1d | Contrast AUC ~0.50 | gate2 `modeb` | same npz | s_contrast 0.5012 (EN), 0.4956 (ZH) | OK | — |
| 1e | Separation p-vs-nm / p-vs-rest | gate2 | same npz | s: sep(p,rest)=0.1514 ✓; disc_logit sep(p,rest)=1.0209, sep(p,nm)=**−0.019**, sep(p,abs)=3.56 | OK numerically; disc head is present-vs-**absent** only, not vs near-miss (RC1) — must not be quoted as near-miss discrimination | MINOR (framing) |
| 1f | ECE iso/platt (Gate-2 half-split) | `calibration` in gate2_results | npz + repo calibrator | iso **0.0485** (stored 0.0974); platt 0.0355 ✓ (stored 0.0355) | **WRONG (iso)** — stored block not reproducible from stored npz+current code | MAJOR |
| 1g | Isotonic gate @1% FPR: EN achieved FPR 0.987 / TPR 0.9965 | gate2 `calibration.gate_isotonic` | npz | 0.0764 / 0.0912 (current code) | **WRONG** — stored values irreproducible; underlying code silently returns an *infeasible* max-prob threshold when no threshold meets target (calib FPR 7.7% at 1% target). See F-2. | MAJOR |
| 1h | Target-FPR rank rule + tie-mass fallback (ZH) | `run_v2_zh.py:630-686`, `eval/recalibration.py` | `gate_metrics__v2zh.json` `deploy_threshold` | rank rule recorded: thr 1.0, TPR 0.8525, FPR 0.0225, overshoot +0.0125, tie_mass 0.0225 | OK (ZH only). **EN `run_v2_core.py` has no rank fallback** — N=1000/N=2000 strict rule returns sentinel `max+1` (thr 2.0, TPR 0.0) and the arm collapses to no_gate. | MAJOR (EN asymmetry; disclosed in §7.6 notes) |
| 2a | Disc head = MLP([z_W_pooled, e_h_pos, e_h_nm, e_h_pos−e_h_nm]) | `train_verifier.py:389-394` | — | Exact match; input dim `d_model + 3*d_out` (`:209`) | OK | — |
| 2b | z_W source / pooling / normalization | `:283-284, 390` | — | **Clean (unmasked) encoder states under `no_grad`**, mean-pooled over the truncated window; **no normalization** of z_W (e_h is L2-normalized, `text_tower.py:150`) | OK as implemented; undocumented asymmetry (detached clean latents vs masked-context predictor path) | MINOR |
| 2c | Residual s = z_nm − z_a, masked predictor | `:334-352`, `masking.py:148-188` | — | Predictor run on masked mel (`apply_window_mask`, `:281`); controls re-scored with **e_h_pos conditioning only** (`pred_ctrl`, `:341`); z-score = (r − median_controls)/std, clip ±3 | OK as implemented; note z_nm is normalized against *pos-conditioned* control distribution (design choice, not a leak) | MINOR |
| 3a | Random init, 4000 steps, batch 8 | `train_verifier_exp.py:54-76, 251` | `verifier_p1_improved/history.json` config | steps 4000 ✓, batch 8 ✓, seed 20261221 ✓, no `--pretrained-encoder` for p1 runs ✓ | OK **for p1 runs only**. WS-D `*_pre960h_*` runs load a pretrained encoder (`train_verifier_exp.py:333-336`) — a blanket "random-init" claim is false for those arms | MAJOR (claim scope) |
| 3b | Early stop on val_fpr_at_95tpr; val ≠ test; checkpoint selection | `train_verifier_exp.py:369-401`, `train_verifier.py:558-564` | history.json | **No early stopping** (loop runs all steps; `val_fpr_at_95tpr` is a monitor only). **Only the final-step checkpoint is saved** (`train_verifier.py:563-564`) — `best_val` is computed and logged, never used to restore weights. Monitor eval uses a **gate-set subset (100/class, `:372-378`)**, i.e. the reported test set | Protocol violated as claimed ("early stop / val≠test / checkpoint selection"): none of the three exists. No selection bias introduced *because* no selection happens — but the claim must be withdrawn | MAJOR |
| 3c | Seeds | configs | history.json | Single seed 20261221 for both p1 runs; scaling ladder uses 3 seeds | OK (single-seed p1 numbers carry no seed variance — state it) | MINOR |
| 4a | EN train 3000 / gate 1800, disjoint | `build_experiment_data.py:389-492` | meta | Train: train-clean-100 backgrounds, train word block (0–300). Gate: **dev-clean** backgrounds, gate word block (300–400), 3×600. Words and utterance pools disjoint ✓ | OK. Caveat: gate backgrounds sampled `rng.integers` **with replacement** from 1500 dev utterances for 1800 items — duplicate backgrounds across classes possible | MINOR |
| 4b | ZH inserted_zh train/gate | `build_experiment_data_zh.py:194-305` | meta | Blocks train 900 / val→gate 300 / test→e2e 300; backgrounds AISHELL train/dev/test | OK (mirrors EN) | — |
| 4c | Masked-span candidate window | `insertion.py` via `scoring.collate_scoring_batch`; `masking.estimate_window_frames` | — | Window = phoneme/syllable count × ms-per-phoneme (EN 60–80 ms, ZH 230–320 ms/syllable), jittered; absent-class span is a **random 0.5 s** span (`build_experiment_data.py:483-485`) | OK; absent span is synthetic by construction (disclosed in code) | — |
| 4d | Holdout voices / cross-TTS honesty | builder | gate2 `cross_tts` | 20% holdout voice (joe / zh holdout) in gate/e2e/pivot; train uses train voices only; `separation_cross_tts` reported separately | OK | — |
| 5a | Harness score→b0→calibrate→gate-eval | `run_v2_core.py:506-911` | gate_metrics | b0 first-pass cached (`run_pivot_e2e.py:540-563`); calibration on pivot_cal (gate-block words, utterance-disjoint from e2e, `run_pivot_e2e.py:179-185`); deploy thresholds from calibration blobs only | OK (word-disjointness asserted in docstring and enforced by block construction; `--stage verify` check exists) | — |
| 5b | `jepa_utt_n100` aggregation (pooling/ties) | `scoring.score_utterance_sliding:566`, `run_v2_core._utt_rows:593-609` | gate_metrics | **Max-pool** over windows (disc_prob) and over candidates (utt stat); empty rows → −inf; disc scores are **saturated float32 probabilities** (29–34% exactly 1.0 in gate2 npz) → tie mass at ceiling, strict 1% rule infeasible | OK as implemented; saturation is the root cause of F-2/F-3 | — |
| 5c | FPR@95TPR definition | `pivot_protocol.py:315-345` | gate_metrics | Smallest unique-score threshold with empirical FPR ≤ target; if none, `max+1` sentinel (TPR 0). No interpolation — correct for a discrete threshold rule | OK (definition sound; sentinel behaviour must be surfaced, see F-3) | — |
| 5d | S-cell 0.9709/0.1050/0.0531 vs baseline 0.9749/0.1125/0.0466 | `WSB_SCALING_NOTES.md:391-393` | `gate_metrics__wsdS1.json` / `__v2zh.json` | **Exact match** (jepa_utt_n100 AUC/FPR@95TPR/ECE-iso) | OK | — |
| 6a | OSUM: "injection transfers to OSUM" (N=100) | `docs/WSB_OSUM_NOTES.md:108-114` | `osum_zh/osum_zh_summary.json` | Deltas quoted (+0.0408 always_boost, +0.0342 jepa_utt, +0.0183 jepa_word) trace to the summary table in the notes; runner exists (`run_osum_zh.py`) | OK as a **delta-over-no_gate** claim on a weak backbone (no_gate recall 0.135); precision==recall==F1 on every OSUM row (zero false insertions) — the claim is about recall delta only | MINOR (scope) |
| 6b | Kimi: "neither variant transcribes" (§10) | `docs/WSB_KIMI_NOTES.md:277+` | `outputs/experiments/kimi_zh/*.json` (probes) | Supported by probe artifacts + committed `_kimi_*.py` diagnostics (grounding 9/10 七-loop, weight integrity 419/419, rope repair). Boundary claim is environment-specific, stated as such | OK (not asserted bare — evidence ladder present; full e2e correctly not run) | — |
| 7a | Builder §F: numbers parsed or hand-typed? verdict computed? | `ws6_build_final_report.py:1508-1783` | `final_headline__v23.json` | Cells rendered **verbatim** (strings) from the artifact; H2H verdicts/deltas **taken from the artifact**, not recomputed in the builder. Computation lives in `scripts/final_v23_fill_headline.py` (per-seed parsing, per-item precision inversion, `h2h_verdict` with ±0.005 tie band) | OK structurally — but §F trust reduces to the fill script + fragments (ZH fragment produced by a separate `unify_zh_numbers.py`, not audited here) | MINOR |
| 7b | §G versatility traceability | `ws6_build_final_report.py:1786-1894` | `wsb_versatility/versatility_table.json` | Gate-quality table parsed; **criterion verdicts computed in code** from parsed AUC/FPR/ECE (≥+0.05, ≤−30%, <0.05). Backbone rows parsed. Kimi block is qualitative → notes §10 | OK | — |
| 8 | "Disc head precision 0.981–0.992 + residual AUC 0.24–0.32 (C3.3/P4.2)" | `V2_PRECISION_PLAN.md:90`, `PROGRESS_REPORT.md:105`, `proposal.md:18` | `v2_phase4_ablations/components_p42.json` | These are **AUCs, not precision**: disc utt-max AUC 0.9813–0.9891 (calibration), 0.981–0.992 (e2e pos-vs-anti, components_p42 `e2e_pos_vs_anti_utt_max`); residual r_a AUC 0.2383–0.2735 → negated 0.68–0.76 | **Mislabelled metric** ("precision" for AUC) — numbers themselves trace. Residual sign-flip is real (AUC < 0.5) | MAJOR (terminology; fix wording everywhere) |

## 3. Code findings

### F-1 — Batch-composition-dependent window truncation (MAJOR)
`src/jepa_bias/training/train_verifier.py:289-300`: every span in a batch is truncated to the **minimum** span length in that batch (`win_len = min(all_lens)`), then targets are sliced `[s : s+win_len]`. A per-item score therefore depends on its batchmates. Gate scoring runs at batch 16, seed 11 (`train_verifier_exp.py:422-425`) — headline AUCs are reproducible only with that exact batching. *Consequence:* scores are not a pure per-item function; cross-run comparisons with different batch sizes/seeds are not strictly comparable. *Remedy:* pad/mask per-item windows instead of truncating to batch min, or fix and document batch composition as part of the protocol (current state is undocumented).

### F-2 — `CalibratedGate.fit` silently returns an infeasible threshold (MAJOR)
`src/jepa_bias/models/calibrator.py:243-251`: when no unique-probability threshold achieves `FPR <= target_fpr`, `chosen` keeps its initial value `thresholds[-1]` (max prob) and `fit` returns normally — no exception, no flag. Verified on EN Gate-2 calibration half: max-prob threshold 0.415584 has **calib FPR 7.7% at a 1% target**, yet is reported as the 1% operating point. The same sentinel pattern exists in `pivot_protocol.py:344` (`max+1`). *Consequence:* any consumer trusting "1% FPR" without re-checking achieved FPR overstates safety; ZH was fixed with the rank fallback (`run_v2_zh.py:630-686`), EN was not. *Remedy:* raise or return an infeasibility flag; gate `run_v2_core` on the same rank fallback as ZH; report achieved FPR next to every target.

### F-3 — Stored Gate-2 calibration block is not reproducible (MAJOR)
`experiments/train_verifier_exp.py:177-238` (`calibrate_and_report`) vs `outputs/experiments/verifier_p1_improved/gate2_results.json`: threshold matches (0.415584) but stored `ece_isotonic` 0.0974 vs recomputed **0.0485**, stored `gate_isotonic` achieved FPR 0.987 / TPR 0.9965 vs recomputed **0.0764 / 0.0912** (Platt block reproduces exactly). ZH iso block reproduces. *Consequence:* the EN calibration numbers in that artifact predate the current code/npZ (stale generation); any citation of EN Gate-2 iso ECE or gate FPR/TPR is unreliable until regenerated. *Remedy:* regenerate with `--skip-train` (or rerun) and diff; add a regeneration check to the chain.

### F-4 — No early stopping / no checkpoint selection; monitor is on the test set (MAJOR)
`train_verifier.py:506-564` (single final save), `train_verifier_exp.py:369-401` (eval on 300 gate items), `train_verifier_zh.py:177-210` (same). The `val_fpr_at_95tpr` monitor (`train_verifier.py:558-561`) never stops or selects; `steps_to_best_val_auc` in history.json is recorded as `None` despite a non-empty `val_history` (inconsistent with `train_verifier_exp.py:405-414` — stale history or older code). *Consequence:* "early stop on val_fpr_at_95tpr" and "val ≠ test" claims are false; harmless to validity only because the final checkpoint is used unconditionally. *Remedy:* drop the claims, or implement best-on-a-disjoint-val-set checkpointing with a real val split (not gate).

### F-5 — `disc_prob` saturation changes the metric vs `disc_logit` (MAJOR, localized)
Harness scores use `disc_prob` (`scoring.score_utterance_sliding:570-574`), Gate-2 JSON reports `disc_logit` AUC. Recomputed from npz: EN logit 0.7440 vs prob **0.7449**; ZH logit 0.7637 vs prob **0.7562** (Δ −0.0075, float32 sigmoid ties: 29–34% of scores are exactly 1.0). *Consequence:* quoting Gate-2 disc_logit AUC for a harness that consumes disc_prob overstates ZH discrimination. *Remedy:* score/report in logit space throughout, or accept saturation and always quote the prob-space number.

### F-6 — Control windows may overlap each other (MINOR)
`src/jepa_bias/training/masking.py:53-89`: `sample_control_windows` only rejects overlap with candidate spans, despite the "non-overlapping" framing in `scoring.py:344-352`. Overlapping controls correlate the z-score denominator (median/std over K=8). *Remedy:* reject control–control overlap or document independence assumption.

### F-7 — "Precision 0.981–0.992" is AUC (MAJOR, terminology)
See claim 8. All occurrences in `proposal.md`, `V2_PRECISION_PLAN.md`, `PROGRESS_REPORT.md`, `V2_2_PIVOT_EXPERIMENT_PLAN.md` should read "AUC 0.981–0.992". The residual 0.24–0.32 range is likewise AUC (`components_p42.json`: r_a 0.2383 at N=0, 0.2735 e2e) — correct as AUC, and the sign-flip (negated 0.68–0.76) is genuinely in the artifact.

### F-8 — ECE binning differs between Gate-2 and harness reports (MINOR)
`verifier_eval.py:91-123` bins over `[min(probs), max(probs)]`; `pivot_protocol.py:257-281` uses fixed `[0,1]`. In the EN/ZH Gate-2 recomputation the two coincided (probs span ~[0.05, 0.42]… actually identical to 4 dp because the fitted isotonic range covered the bins — verified: fixed-bin = range-bin for both). But definitionally they are different statistics; Gate-2 ECE must not be compared directly with CV5 ECE in `gate_metrics` without noting this. (Platt Gate-2 ECE reproduces exactly.)

### F-9 — §F builder trusts the fill artifact for verdicts (MINOR)
`ws6_build_final_report.py:1601-1641` renders H2H verdicts/deltas from `final_headline__v23.json` as stored. The fill script (`final_v23_fill_headline.py:95-112, 355-385`) does compute them (tie band ±0.005, false_accept sign-flipped), and EN precision inversion (`:56-92`) is mathematically sound given the harness definition (`e2e_eval.py:224-261`: R=0 ⇒ P=0; R>0 ⇒ P = R·F1/(2R−F1)). Residual risk: ZH cells come from `zh_unified__v23.json` via `unify_zh_numbers.py`, which was **not** audited in this pass. *Remedy:* audit the ZH fragment builder before the next report build; have the ws6 builder recompute/verify H2H deltas from the main table as a sanity check.

### F-10 — Server builder dirty at audit time (MINOR, process)
Server `scripts/ws6_build_final_report.py` has +741 uncommitted lines vs HEAD (Edith's §H work). This audit pins local `0978972`. Re-run a diff check after commit; do not cite server-generated HTML from the dirty tree.

## 4. Headline verdicts

- **Gate-2 (Mode B residual): FAILS as reported — honestly.** s AUC 0.5462 (EN) / 0.5336 (ZH), separation 0.15/0.17, `go=False` in both artifacts. Recomputed and confirmed. The residual is not the working signal.
- **Disc head (present-vs-rest): WORKS, with the RC1 boundary.** AUC 0.744 (EN) / 0.764 (ZH, prob-space 0.756), driven entirely by present-vs-absent (sep 3.56–4.80); present-vs-nearmiss AUC 0.50–0.53 (chance). Any claim beyond "presence vs absent" is unsupported.
- **Utterance-level calibrated gate (harness): WORKS at N≤500.** jepa_utt AUC 0.989 (EN N=100) / 0.975 (ZH N=100), FPR@95TPR 0.055/0.113, ECE-iso CV5 0.026/0.047. **At N=1000 (EN) and word-level everywhere, the strict 1% rule is infeasible** (saturation) and the deployed arm is inert (TPR 0.0) — a thresholding failure, not discrimination failure (AUC 0.9819 at EN N=1000). ZH deployment uses the rank fallback with honest overshoot (+1.25pp).
- **Training protocol claims: PARTLY FALSE.** 4000 steps / batch 8 / seed confirmed; "early stopping", "val ≠ test", "checkpoint selection" do not exist; p1 runs are random-init, `pre960h` ladder arms are not.
- **Data discipline: SOUND.** Word blocks and utterance pools are disjoint (train/dev/test); cross-TTS holdout 20% reported separately. Gate background resampling with replacement is the only (minor) wrinkle.
- **WS-A/WS-B transfer:** OSUM delta claim traces to artifacts (weak-backbone recall delta, zero false insertions); Kimi boundary claim is evidence-backed (probe JSONs + committed diagnostics), correctly scoped as "in this environment".
- **§F/§G report numbers:** §G verdicts are computed from artifacts in code; §F cells/verdicts are computed one step upstream (fill script) and rendered verbatim — trustworthy conditional on the unaudited ZH fragment builder. The stored EN Gate-2 calibration block (F-3) is the one artifact that does not regenerate.

## 5. Fix list (priority order)

1. **(MAJOR) Regenerate `verifier_p1_improved/gate2_results.json` calibration block** from the stored npz and re-verify every number (F-3); make EN isotonic gate report the infeasible fallback explicitly (F-2).
2. **(MAJOR) Port the rank-fallback deploy threshold to `run_v2_core.py`** (mirroring `run_v2_zh.py:630-686`) or keep N=1000 EN rows explicitly marked inert (F-2/F-3).
3. **(MAJOR) Withdraw or implement early-stopping/val/checkpoint-selection claims**; use the final checkpoint openly, or add a true disjoint val split (F-4).
4. **(MAJOR) Decide logit- vs prob-space scoring once**; report the same quantity the harness consumes (F-5). Quote ZH disc AUC as 0.7562 (prob) or 0.7637 (logit), labelled.
5. **(MAJOR) Rename "precision 0.981–0.992" → "AUC 0.981–0.992"** in proposal/plan/progress docs (F-7).
6. **(MAJOR) Scope the random-init claim** to p1 runs; label `pre960h` arms as encoder-pretrained (claim 3a).
7. **(MINOR) Fix window truncation to batch min** (F-1) or document batching as protocol.
8. **(MINOR) Reject control–control overlap** in `sample_control_windows` (F-6).
9. **(MINOR) Audit `scripts/unify_zh_numbers.py`** before the next §F build; add H2H delta recomputation check in ws6 (F-9).
10. **(MINOR) Commit or stash the server builder delta** and re-pin after Edith's §H work lands (F-10).
