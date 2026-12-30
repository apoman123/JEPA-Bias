# WER-Fix Search State (cron wer-fix-search, job b557c38772e5)

Goal (EN, N=100, 3 seeds, FPR 0.01, gate firing = jepa_utt_gate):
beat ALL gated/faithful baselines on ALL FIVE metrics:
recall > 0.1683, F1 > 0.1659, precision > 0.1659 (DVPA binding),
false_accept = 0.0000, overall WER < 0.1257 (DVPA binding).
no_gate (WER floor 0.1156) / always_boost (recall ceiling 0.3200)
are controls -- not beatable by construction, do not chase.

Current best: full-subword alpha=2.25: recall 0.2058, F1 0.2050,
precision 0.2054, FA 0.0000, WER 0.1397 (only WER loses).

## Tried mechanisms (verdicts)

- uniform alpha sweep (1.0-8.0, fine 1.25-3.5): frontier smooth;
  alpha=2.25 Pareto-dominates alpha=2.0. No double-beat of DVPA.
- disc top-K {5,10,15,20,30} x alpha {2.0,2.5,3.0,4.0}: dominated
  by full-list at same alpha on recall. REJECTED.
- disc-score-scaled alpha (linear p1/p2, sigmoid T0.5/T1.0,
  alpha_max 3.0/4.0): only 2/8 configs beat matched uniform by
  <=0.008 WER. MARGINAL / REJECTED as primary path.
- repetition_penalty {1.5,2.0,3.0} x alpha {2.0,3.0,4.0}:
  alpha=2.0 WER +0.078 worse; alpha=4.0 -0.112 but still 0.246.
  REJECTED (not the ZH root cause).
- first-token-only x alpha {2.25,3.0,4.0} + margin-relative
  Delta {1.0,2.0} x alpha {3.0,4.0}: DONE (deleg_3c2e754d,
  0bbaa0d/e1b7f47, policy_fix_en.json). NEGATIVE, verified:
  fto_a2.25 recall 0.1992 (below 0.2058) WER 0.1391 (-0.0006);
  fto_a3.0/a4.0 track full-subword frontier almost exactly;
  mgn_d2.0 recall 0.1975 WER 0.1397 (identical to full a2.25);
  mgn_d1.0 recall collapses to 0.1425. Key insight: fragility
  is caused by boosting the FIRST token itself into a wrong
  completion, not by continuation subwords; fix must act on
  WHICH words are injected or post-decode correction, not on
  subword count / logit closeness. best_fix=none.
- ZH mirror (first-token-only + margin-relative, alpha {3.0,4.0}):
  DONE (deleg_e08f4e87, 2066ce8, f1_zh_fix.json). NEGATIVE,
  verified: fto_a3.0 CER 0.2648 (-0.0018) but recall -0.0075
  (outside +-0.005); fto_a4.0 recall 0.1892 (within tol) but CER
  0.2701 > 0.2666; margin configs >=0.015 recall below ref;
  no alpha=4.0 fix keeps recall >= 0.2033 with CER < 0.2683.
  Consistent with token granularity: ZH words mostly single-token
  (1.43 avg), little continuation damage to remove. Primary
  unchanged (alpha=3.0).

## Queue (next untried, re-ordered by EN-fix evidence)

(a) top-1 candidate only + first-token-only (inject only the
    highest-disc candidate, first token only), alpha {3.0,4.0}
    -- addresses "which words", highest prior after EN fix.
    DONE (deleg_427a84bb, 54e6abe, policy_top1_en.json). NEGATIVE,
    verified: top1_full_a4.0 recall 0.2100 WER 0.1668 (worse than
    alpha=2.25 0.1397); top1_fto_a4.0 recall 0.2042 WER 0.1652;
    others below recall floor. Restricting candidate count does
    not cut WER proportionally -- damage is per-injection, not
    per-candidate-count. best_top1=none, dvpa_sweep=False.
(b) two-pass window decode: decode no_gate first; if gate fires,
    re-decode with bias restricted to a time window around the
    detected hotword span (needs span alignment via word
    timestamps from pass 1).
    DONE (deleg_655b8ec9, 00e5a2f, policy_twopass_en.json). NEGATIVE,
    verified: twopass_full_a3.0 recall 0.1842 WER 0.1397 (recall
    -0.0216); twopass_full_a4.0 recall 0.2108 WER 0.1589 (WER
    worse); twopass_fto_a4.0 recall 0.2033 WER 0.1634. Window
    restriction trades recall for WER along the same frontier.
    Note: word_timestamps unsupported (transformers 5.27.1),
    segment-timestamp fallback used. best_twopass=none.
(c) first-token-only x margin-relative combined (alpha {3.0,4.0},
    Delta {1.0,2.0}) -- low prior: both components failed alone.
    DONE (deleg_aab6d080, 1cfbb50, policy_fto_mgn_combined_en.json).
    NEGATIVE, verified from disk: d1.0 a3.0/a4.0 identical
    recall 0.1358 F1 0.1358 prec 0.1358 FA 0.0000 WER 0.1198
    (recall collapse, alpha-invariant); d2.0 a3.0/a4.0 identical
    recall 0.1908 F1 0.1900 prec 0.1893 FA 0.0000 WER 0.1402
    (worse than full a2.25 on recall and WER). Combined = no
    interaction benefit; each component's failure mode persists.
    best_combined=none, dvpa_sweep=False.
(d) first-token-only with stronger alpha {3.5,4.0,5.0} -- low
    prior: fto tracks frontier at 2.25/3.0/4.0.
    DONE (deleg_690f40ad, 467f65c, policy_fto_strong_en.json;
    alpha=4.0 prior in policy_fix_en.json). NEGATIVE, verified:
    fto_a3.5 recall 0.2717 F1 0.2427 prec 0.2194 FA 0.0000
    WER 0.2782; fto_a5.0 recall 0.3442 F1 0.2532 prec 0.2003
    FA 0.0000 WER 0.6806. WER monotonic in alpha -- stronger
    first-token boost hijacks more, not less. best_strong=none.
(e) margin-relative Delta {0.5,1.5} x alpha {4.0,5.0} -- low
    prior: Delta=1.0/2.0 already bracketed the behavior.
    DONE (deleg_c1798b03, c79df34, policy_margin_delta_en.json).
    NEGATIVE, verified: d0.5 a4.0/a5.0 identical recall 0.1217
    WER 0.1154 (recall collapse); d1.5 a4.0/a5.0 identical
    recall 0.1650 WER 0.1282 (fails recall/F1/prec AND WER
    vs DVPA). Alpha-invariant -- eligibility, not magnitude,
    is binding. best_margin_delta=none.
(f) per-candidate disc-score weight x first-token-only
    DONE (deleg_2e9e5745, 1c9942a, policy_disc_weight_fto_en.json).
    NEGATIVE, verified: disc_lin_a3.0 recall 0.2425 WER 0.2289;
    disc_lin_a4.0 recall 0.2975 WER 0.3618; disc_med_a3.0
    recall 0.2167 WER 0.1654; disc_med_a4.0 recall 0.2583
    WER 0.2375. All pass recall/F1/prec/FA, all fail WER
    (>0.165 > 0.1397). Weighting reallocates damage, does not
    remove it. best_disc_weight=none.
(g) alpha decay schedule (high first 3 steps, taper to 0.5x),
    alpha0 {3.0,4.0}
    DONE (deleg_11922c0a, c9ed268, policy_alpha_decay_en.json).
    NEGATIVE, verified: decay_a3.0 recall 0.2433 F1 0.2258
    prec 0.2107 FA 0.0000 WER 0.2252; decay_a4.0 recall 0.2867
    WER 0.3417. Tracks constant-alpha frontier. best_decay=none.

## Queue exhausted (2026-12-29)

All mechanisms (a)-(g) plus first-token-only / margin-relative
alone are DONE and NEGATIVE (verified from disk). No config
beats full-subword alpha=2.25 on recall with lower WER, and
none beats DVPA on all five metrics. EN primary stays
alpha=2.25. Honest negative-results section added to the
final report (wer_fix_search_html in
scripts/ws6_build_final_report.py). Cron job b557c38772e5
to be REMOVED on this fire.

## Data expansion (deleg_b6fae289, dispatched 2026-12-29)

User directive: maximize training data by any method for both
tracks. EN existing 6100 items (train 3000 + gate 1800 + e2e
1000 + nm 300 + scale 300); ZH existing 2500 (gate 1800 +
e2e 700). Background pool segments_960h/train.json = 262,969
segments (anti items nearly free); vocab core EN 500 / ZH 1500.
SCALED TARGETS (user: quantities in tens of thousands):
generate EN +30,000 pos (5 piper voices) + 20,000 anti
(segments_960h, no TTS), ZH +20,000 pos (huayan) + 10,000
anti, via build_experiment_data{,_zh}.py stage_insert with
fresh seed offsets, disjoint from held-out e2e_pos seed
20261223 (hash-verified). Multi-process piper rendering
(8+ workers). Then retrain ranking heads on expanded pools
(EN ~52,100, ZH ~32,500) with superset features + list
resampling; decode top-1/top-3 if selection improves.
GPU-wait behind both disc_rank runs. Fallback: original
targets (EN +8000/+3000, ZH +4000/+1500) or distractor-
resampling on existing pools if generation is blocked;
report achieved counts honestly.

## ZH disc_rank verdict (deleg_3f79411b, 379ef19)

DONE. Production ZH head per-candidate top-1 = 0.005,
in-list AUC 0.401 (anti-predictive; utt gate works only via
saturation). Retrained cross-encoder (800 train items):
top-1 0.37, AUC 0.513 -- relative gain, absolute fail
(gate 0.65/0.80 not met). Sanity top-1 decode a3.0: recall
0.17 CER 0.2615 (recall below primary 0.1933). Primary
unchanged. Expanded ZH pool (20k pos + 10k anti) is the
next test via disc_rank_expanded_driver (queued).
EN disc_rank (deleg_d52fb5ae): IN FLIGHT (feature
extraction, expanded-data steer applied: 5800-item pool,
superset features, list resampling).

## EN disc_rank verdict (deleg_d52fb5ae, 7b399b0)

DONE. Selection did NOT improve: top-1 ~0.00 for ALL configs
(incl. production head logit-space top-1 0.0050, in-list AUC
0.5115). Prob-space top-1 0.4700 was a tie artifact (true word
always index 0; saturated probs tie). Retrained heads improve
in-list AUC only to 0.63 max (zw_eh h256 LambdaRank); width
64/256/1024 all flat (capacity NOT the bottleneck); named
losses (ListNet/ListMLE/top-k/LambdaRank) and cross-encoder
all ~top-1 0.00. Sanity top-1 decode: recall 0.1175 (no better
than no_gate). Limitations: features = top-3 windows by
ORIGINAL disc_logit only (true aligned window may be excluded);
training pool only 2400 items (first 1000 train + 800 gate +
anti/nm), not full 5800. Primary unchanged (alpha=2.25).
Next: expanded-pool retrain (disc_rank_expanded_driver,
topk=3 superset 200, 20k items) + all-windows (topk>=16)
follow-up if top-1 stays ~0.

## Window-bias check (probe_window_bias.py, 30 held-out pos items)

HYPOTHESIS (1) REFUTED: true candidate's top-1 disc_logit window
overlaps ground-truth pos_span_s in 100% of items (top-3 also
100%; span windows are 20.1% of all windows). Window selection
by disc_logit does NOT exclude the aligned window -- the head
localizes the true word correctly. Selection failure is in the
features/head discrimination itself (in-list AUC 0.51-0.63),
not window coverage. All-windows experiment (deleg_cb900878)
is now a confirmation run (expected negative); next real lever
is ced_proj contrastive features or encoder unfreezing.

## Rules

- One experiment at a time on GPU1; never dispatch while another
  is running.
- Verify artifact numbers from disk; never trust subagent summaries.
- On goal met: fold into final report (EN primary + sensitivity +
  balance section + section 8), rebuild, scp HTML, commit+push,
  REMOVE cron job b557c38772e5.
- On queue exhausted: honest negative-results report update, then
  REMOVE cron job b557c38772e5.
