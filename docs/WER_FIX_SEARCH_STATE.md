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
  Delta {1.0,2.0} x alpha {3.0,4.0}: IN FLIGHT (deleg_3c2e754d,
  EN). ZH mirror IN FLIGHT / queued (deleg_e08f4e87).
  Early EN signals (seed 1): fto_a2.25 recall 0.2000 WER 0.1443
  (worse than full-subword 0.2058/0.1397); mgn_d1.0_a3.0 recall
  0.1425 (too restrictive); mgn_d2.0_a3.0 recall 0.2000 WER 0.1442.
  Await 3-seed verdicts.

## Queue (next untried, in order)

(a) first-token-only x margin-relative combined (alpha {3.0,4.0},
    Delta {1.0,2.0})
(b) first-token-only with stronger alpha {3.5,4.0,5.0}
(c) margin-relative Delta {0.5,1.5} x alpha {4.0,5.0}
(d) top-1 candidate only + first-token-only, alpha {3.0,4.0}
(e) alpha decay schedule (high first 3 steps, taper to 0.5x),
    alpha0 {3.0,4.0}
(f) per-candidate disc-score weight x first-token-only
(g) two-pass window decode (last resort)

## Rules

- One experiment at a time on GPU1; never dispatch while another
  is running.
- Verify artifact numbers from disk; never trust subagent summaries.
- On goal met: fold into final report (EN primary + sensitivity +
  balance section + section 8), rebuild, scp HTML, commit+push,
  REMOVE cron job b557c38772e5.
- On queue exhausted: honest negative-results report update, then
  REMOVE cron job b557c38772e5.
