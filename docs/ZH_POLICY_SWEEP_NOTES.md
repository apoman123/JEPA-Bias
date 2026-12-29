# ZH policy sweep — COMPLETE, win vs AFG (best: full_list alpha 3.0)

Date: 2026-12-29 (re-run). Script: `experiments/run_zh_policy_sweep.py`.
Artifact: `outputs/experiments/wsb_zh/f1_zh_policy_sweep.json`
(`status: COMPLETE`, `grid_size: 11`, wall-clock 1833.2 s, GPU1 only,
`PYTHONPATH=/home/apoman/FireRedASR`, `~/JEPA-Bias/.venv-gpu/bin/python`).
Preflight passed on the second launch (first launch stopped: no
`PYTHONPATH`, `fireredasr` not importable — fixed by setting it, per the
prior run's notes; no numbers were produced by that launch).

## Fix vs prior STOP run

The prior sanity used alpha=4.0, but F.1b `jepa_utt_gate` was decoded at
`run_wsb_zh_firered.ALPHA_DEFAULT = 1.0`. Sanity is now
`full_list`, FPR 0.01, **alpha=1.0**, reusing the glue decode cache via
`W.cache_path_for('jepa_utt_gate', 1.0, seed, 100, set_name, BATCH,
n_rows)` (verified signature `arm, alpha, seed, n, set_name, batch,
n_rows`). `all_hit` is back in the sanity `ok` condition, with
reproduction within 0.001 of recall 0.1567 / CER 0.2635.

**Sanity reproduced: YES** — all 6 seed×set files were glue cache hits;
seed-means recall 0.1567, F1 0.1567, precision 0.1567,
false_accept 0.0033, CER 0.2635 (exactly the F.1b targets).

`decode_set` now reuses the glue cache for any `full_list` point at
FPR 0.01 (FPR 0.01 == glue `DEPLOY_FPR`, same resolver, `ns=(0, 100)`),
so alpha 1.0 (sanity) and alpha 4.0 (prior run, decoded into the glue
cache) are both cache hits — no re-decode. All other points decode
fresh into `outputs/experiments/wsb_zh/cache_policy/`.

## Full grid

AFG reference: recall > 0.1733, F1 > 0.1728, precision > 0.1725,
false_accept < 0.0067, CER < 0.2683 (all five must win). Seed-mean ±
population std over 3 seeds; every point resolved to utt threshold 1.0.

| point | thr | recall | F1 | precision | FA | CER | AFG verdict |
|---|---|---|---|---|---|---|---|
| full_list_fpr0.01_a1 (sanity) | 1.0 | 0.1567 | 0.1567 | 0.1567 | 0.0033 | 0.2635 | loss (R/F1/P) |
| full_list_fpr0.01_a1.5 | 1.0 | 0.1692 | 0.1692 | 0.1692 | 0.0033 | 0.2648 | loss (R/F1/P) |
| full_list_fpr0.01_a2 | 1.0 | 0.1783 | 0.1783 | 0.1783 | 0.0033 | 0.2662 | **WIN** |
| full_list_fpr0.01_a2.5 | 1.0 | 0.1867 | 0.1867 | 0.1867 | 0.0033 | 0.2672 | **WIN** |
| full_list_fpr0.01_a3 | 1.0 | 0.1933 | 0.1931 | 0.1929 | 0.0033 | 0.2666 | **WIN (best)** |
| full_list_fpr0.01_a4 | 1.0 | 0.2033 | 0.2026 | 0.2023 | 0.0033 | 0.2725 | loss (CER only) |
| topk_fpr0.01_a2_k10 | 1.0 | 0.1608 | 0.1608 | 0.1608 | 0.0033 | 0.2639 | loss (R/F1/P) |
| topk_fpr0.01_a4_k10 | 1.0 | 0.1775 | 0.1775 | 0.1775 | 0.0033 | 0.2648 | **WIN** |
| topk_fpr0.01_a2_k30 | 1.0 | 0.1600 | 0.1600 | 0.1600 | 0.0033 | 0.2658 | loss (R/F1/P) |
| topk_fpr0.01_a4_k30 | 1.0 | 0.1767 | 0.1767 | 0.1767 | 0.0033 | 0.2700 | loss (CER only) |
| full_list_fpr0.02_a4 | 1.0 | 0.2033 | 0.2026 | 0.2023 | 0.0033 | 0.2725 | loss (CER only) |

## FPR collapse (verified)

The FPR 0.02 confirmation point is **bit-identical in aggregate** to
the FPR 0.01 alpha-4.0 point (recall 0.2033, F1 0.2026, precision
0.2023, FA 0.0033, CER 0.2725; same per-seed values). All FPRs resolve
to utt threshold 1.0 (strict-FPR rule infeasible at the disc-head
ceiling tie mass 0.0225; rank fallback), so **FPR is not an effective
axis** on this basis — only alpha and K move the metrics.

## Best point / win

- **Best point: `full_list_fpr0.01_a3`** — highest recall among AFG
  wins: recall 0.1933, F1 0.1931, precision 0.1929, FA 0.0033,
  CER 0.2666 (beats AFG on all five).
- **Win vs AFG: YES.** Winning points: full_list alpha {2.0, 2.5, 3.0}
  and topk alpha 4.0 K=10. Alpha 4.0 full-list has the highest recall
  (0.2033) but loses only on CER (0.2725 > 0.2683).
