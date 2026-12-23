# Phase-4 ablations summary (real runs / cached artifacts)

## Recalibrated operating points (N=1000, disc utt-max)

- ceiling diagnosis: {"max_score": 1.0, "n_neg": 150, "n_pos": 150, "n_neg_at_max": 2, "n_pos_at_max": 124, "tie_mass_frac": 0.013333, "granularity": 0.006667}

- **rank1pct**: thr=1.00000000 cal_TPR=0.8267 cal_FPR=0.013333 (target 0.01, overshoot 0.333 pp) -- rank rule cannot hit exact 1% at ceiling ties
- **strict5pct**: thr=0.99999905 cal_TPR=0.94 cal_FPR=0.046667 (target 0.05, overshoot None pp)

## Recal e2e (N=1000, 3 seeds, alpha=4)

| variant | recall | anti_fa | overall_wer | gate_tpr |
|---|---|---|---|---|
| rank1pct (seed 20261221) | 0.2533 | 0.0 | 0.3214 | 0.7733 |
| strict5pct (seed 20261221) | 0.2867 | 0.0 | 0.4571 | 0.9133 |
| rank1pct (seed 20261222) | 0.2733 | 0.0 | 0.3236 | 0.7867 |
| strict5pct (seed 20261222) | 0.3133 | 0.0 | 0.3688 | 0.9467 |
| rank1pct (seed 20261223) | 0.28 | 0.0 | 0.3674 | 0.7733 |
| strict5pct (seed 20261223) | 0.3267 | 0.0 | 0.4842 | 0.96 |

## P4.2 component ablation (which signal carries precision)

- pivot_cal N=0 disc: AUC=0.9761 FPR@95TPR=0.1125 TPR@1%=0.815
- pivot_cal N=0 ra: AUC=0.2383 FPR@95TPR=0.98 TPR@1%=0.0
- pivot_cal N=0 ra_negated: AUC=0.7617 FPR@95TPR=0.7175 TPR@1%=0.0125
- pivot_cal N=0 car: AUC=0.5973 FPR@95TPR=0.9225 TPR@1%=0.02
- calibration N=100 utt-max: disc AUC=0.9891 FPR@95TPR=0.055 | car AUC=0.5819 FPR@95TPR=0.825
- calibration N=500 utt-max: disc AUC=0.9813 FPR@95TPR=0.1 | car AUC=0.5714 FPR@95TPR=0.875
- calibration N=1000 utt-max: disc AUC=0.9819 FPR@95TPR=0.1067 | car AUC=0.5776 FPR@95TPR=0.8
- e2e pos-vs-anti N=0 utt-max AUC: 
- e2e pos-vs-anti N=100 utt-max AUC: disc=0.988 ra=0.2735 car=0.5832
- e2e pos-vs-anti N=500 utt-max AUC: disc=0.9814 ra=0.2992 car=0.6026
- e2e pos-vs-anti N=1000 utt-max AUC: disc=0.9916 ra=0.3229 car=0.6069

verdict: disc-head utt-max carries the precision signal (AUC ~0.98); CAR retrieval is near chance at utt level; the Mode-A residual is weak and sign-inverted in the cached blobs (see ra_negated). Per-N ra is a coverage gap (dropped at scoring time); e2e-blob ra covers the deployment split.

## Policy table at alpha=4 (cached v2)

| N | arm | recall | ower | regression | u_wer |
|---|---|---|---|---|---|
| 0 | no_gate | 0.1175 | 0.1156 | 0.0 | 0.1817 |
| 0 | always_boost | 0.3375 | 0.3832 | 0.2676 | 0.7404 |
| 0 | car_word_gate | 0.1225 | 0.1165 | 0.0009 | 0.1841 |
| 0 | car_utt_gate | 0.125 | 0.1165 | 0.0009 | 0.1844 |
| 0 | jepa_word_gate | 0.1733 | 0.1468 | 0.0312 | 0.2362 |
| 0 | jepa_utt_gate | 0.3067 | 0.3281 | 0.2125 | 0.6026 |
| 100 | no_gate | 0.1175 | 0.1156 | 0.0 | 0.1817 |
| 100 | always_boost | 0.32 | 0.3956 | 0.28 | 0.8039 |
| 100 | car_word_gate | 0.1225 | 0.1165 | 0.0009 | 0.1841 |
| 100 | car_utt_gate | 0.12 | 0.1266 | 0.011 | 0.2008 |
| 100 | jepa_word_gate | 0.1992 | 0.1709 | 0.0553 | 0.3455 |
| 100 | jepa_utt_gate | 0.3042 | 0.3586 | 0.243 | 0.7037 |
| 500 | no_gate | 0.128 | 0.1155 | 0.0 | 0.1963 |
| 500 | always_boost | 0.3213 | 0.3841 | 0.2686 | 0.7926 |
| 500 | car_word_gate | 0.1333 | 0.1168 | 0.0013 | 0.1996 |
| 500 | car_utt_gate | 0.128 | 0.1156 | 0.0001 | 0.1963 |
| 500 | jepa_word_gate | 0.196 | 0.1882 | 0.0727 | 0.3772 |
| 500 | jepa_utt_gate | 0.2853 | 0.3431 | 0.2276 | 0.6621 |
| 1000 | no_gate | 0.14 | 0.14 | 0.0 | 0.2299 |
| 1000 | always_boost | 0.3178 | 0.4812 | 0.3412 | 1.0433 |
| 1000 | car_word_gate | 0.14 | 0.1401 | 0.0001 | 0.2306 |
| 1000 | car_utt_gate | 0.14 | 0.14 | 0.0 | 0.2299 |
| 1000 | jepa_word_gate | 0.2022 | 0.2602 | 0.1202 | 0.6231 |
| 1000 | jepa_utt_gate | 0.14 | 0.14 | 0.0 | 0.2299 |

## Alpha sweep (N=100)

| seed | alpha | recall | ower | u_wer | anti_fa |
|---|---|---|---|---|---|
| 20261221 | 1.0 | 0.1425 | 0.117 | 0.1842 | 0.0 |
| 20261221 | 2.0 | 0.2 | 0.1442 | 0.2461 | 0.0 |
| 20261221 | 4.0 | 0.3025 | 0.3536 | 0.7052 | 0.0 |
| 20261221 | 8.0 | 0.5425 | 2.3091 | 5.5395 | 0.0 |
| 20261222 | 1.0 | 0.1425 | 0.1231 | 0.2002 | 0.0 |
| 20261222 | 2.0 | 0.1975 | 0.1386 | 0.2281 | 0.0 |
| 20261222 | 4.0 | 0.3025 | 0.3503 | 0.6407 | 0.0 |
| 20261222 | 8.0 | 0.525 | 2.1957 | 4.9863 | 0.0 |
| 20261223 | 1.0 | 0.1425 | 0.1185 | 0.1867 | 0.0 |
| 20261223 | 2.0 | 0.195 | 0.1363 | 0.2192 | 0.0 |
| 20261223 | 4.0 | 0.3075 | 0.3718 | 0.7651 | 0.0 |
| 20261223 | 8.0 | 0.525 | 2.2105 | 5.1766 | 0.0 |

## Top-K injection (N=100, alpha=4)

| seed | K | recall | ower | u_wer | gate_tpr |
|---|---|---|---|---|---|
| 20261221 | 10 | 0.2125 | 0.1761 | 0.2973 | 0.4825 |
| 20261221 | 30 | 0.225 | 0.1997 | 0.3675 | 0.535 |
| 20261222 | 10 | 0.205 | 0.1601 | 0.2876 | 0.4975 |
| 20261222 | 30 | 0.215 | 0.1688 | 0.3011 | 0.5525 |
| 20261223 | 10 | 0.2225 | 0.1903 | 0.3318 | 0.5125 |
| 20261223 | 30 | 0.2375 | 0.2025 | 0.3437 | 0.5625 |

## Recal rank-1% gate + Top-K injection (N=1000)

| seed | K | recall | ower | u_wer | gate_tpr |
|---|---|---|---|---|---|
| 20261221 | 10 | 0.22 | 0.1874 | 0.2993 | 0.4067 |
| 20261221 | 30 | 0.22 | 0.1876 | 0.3008 | 0.4067 |
| 20261222 | 10 | 0.2333 | 0.1907 | 0.3142 | 0.4733 |
| 20261222 | 30 | 0.22 | 0.1888 | 0.3085 | 0.4733 |
| 20261223 | 10 | 0.2133 | 0.1795 | 0.2994 | 0.4 |
| 20261223 | 30 | 0.2133 | 0.1806 | 0.3006 | 0.4067 |

## Paired bootstrap CIs (recal vs inert / no_gate)

- rank1pct_vs_inert: diff=0.1289 CI95=[0.0733, 0.1889] (n_seeds=3)
- rank1pct_recall_vs_no_gate: diff=0.1289 CI95=[0.0733, 0.1889] (n_seeds=3)
- rank1pct_ower_vs_no_gate: diff=0.1975 CI95=[0.071, 0.3518] (n_seeds=3)
- strict5pct_vs_inert: diff=0.1689 CI95=[0.1067, 0.2355] (n_seeds=3)
- strict5pct_recall_vs_no_gate: diff=0.1689 CI95=[0.1067, 0.2355] (n_seeds=3)
- strict5pct_ower_vs_no_gate: diff=0.2967 CI95=[0.1362, 0.4844] (n_seeds=3)
