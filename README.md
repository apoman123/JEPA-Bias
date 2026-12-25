# JEPA-Bias

JEPA-based predictive verification for precision-gated contextual biasing ASR.

Implementation of the research proposal **JEPA-Bias**: instead of hand-crafted
acoustic-evidence gates (CAR-style cosine alignment, threshold heuristics),
a *learned verifier* scores candidate hotwords on JEPA representations with a
**discriminative head** — design motivation is a **conditional latent
prediction residual** ("if this hotword were really in this audio, could the
model predict its latent representation from context?"), but per our own P4.2
ablation the residual signal is weak/sign-flipped (AUC 0.24–0.32) and the
disc-head on JEPA representations carries the precision signal (AUC
0.981–0.992); the residual is presented as design motivation + ablated
component, not the empirically active signal. Scores are calibrated to
probabilities so the gate runs at a target false-accept rate — a **calibrated
empirical false-accept control** (not a distribution-free probabilistic
guarantee; LTT/CRC conformal threshold selection is future work).

## Status

**Gate 0 scope complete**: every mechanism runs end-to-end on synthetic audio,
CPU-only, deterministic; unit/integration/system tests green; one-command
reproduction.

- [x] Repo skeleton, configs, models, training, eval, integration modules
- [x] Unit / integration / system tests (synthetic data, no downloads)
- [x] `run_smoke.py` one-command Gate-0 run + JSON report contract
- [x] Ablation matrix + stats + runner (proposal §6.5): 22 specs / 239 runs; `run_ablations.py --dry-run/--demo`
- [x] Benchmark/SOTA baseline registry (proposal §6.6): 11 datasets / 32 baselines / 3-tier strategy
- [x] Dataset download+conversion (HF arrow format): `scripts/download_datasets.py` + unified schema (sources verified 2026-12-21)
- [x] Condition-alignment checker (proposal §6.6.5): competitor conditions machine-checked in CI
- [ ] Real-data pipeline (LibriSpeech/AISHELL, real TTS/G2P, GPU training) — M1+
- [ ] cbias toolkit fork for the unified evaluation protocol — M1+

See [docs/roadmap.md](docs/roadmap.md) for the M1–M6 plan and known debts.

## Setup (uv)

```bash
uv sync                      # creates .venv, installs torch (CPU) + deps
uv run pytest -m unit        # fast unit tests (~1 s)
uv run pytest -m integration # cross-module tests
uv run pytest -m system      # end-to-end + smoke subprocess
uv run pytest                # everything
```

Python 3.11–3.12 (`.python-version` pins 3.12; uv fetches a managed interpreter
if the system Python is outside the range).

## One-command smoke run (Gate 0)

```bash
uv run python scripts/run_smoke.py
```

Pipeline: synthetic corpus → TTS-style insertion → tiny verifier training →
Mode A/B scoring → Platt calibration + target-FPR gate → sparse-mask logits
fusion into a mock frozen ASR → metric report. Writes
`outputs/smoke_report.json`; exit code 0 = PASS.

Full reproduction (all test tiers + smoke):

```bash
bash scripts/reproduce.sh
```

## Layout

```
configs/            # smoke.yaml (CI), verifier_base.yaml (proposal §12 initial values),
                    # eval_protocol.yaml (unified eval protocol), datasets.yaml (manifest),
                    # ablations.yaml (proposal §6.5 matrix: 22 specs / 239 runs),
                    # experiment_conditions.yaml (competitor condition profiles, §6.6.5)
scripts/            # run_smoke.py, run_ablations.py, download_datasets.py, run_tests.sh, reproduce.sh
docs/               # proposal (md/html) / architecture / proposal mapping / ablations /
                    # benchmarks / datasets / experiment_conditions / config / testing / roadmap
src/jepa_bias/
├── audio/          # log-mel frontend, resampling, energy VAD
├── data/           # GMM anchor, synthetic corpus, insertion pipeline, hotword
│                   # lists + near-miss generation, false-accept mining
├── models/         # JEPA encoder, conditional predictor, text tower,
│                   # isotonic/Platt calibrators + FPR gate
├── training/       # losses, window masking/normalization, verifier trainer
├── ablations/      # matrix loader, stats protocol (bootstrap/McNemar/Holm),
│                   # run_matrix runner + config-hash ledger (§6.5)
├── benchmarks/     # dataset + SOTA baseline registry, tier/strategy checks (§6.6)
├── eval/           # e2e metrics (WER/B-WER/U-WER/anti-context/KER), verifier
│                   # metrics (AUC/FPR@TPR/ECE), attribution, cbias harness
└── integration/    # sparse-mask logits fusion, CTC dynamic-vocab boosting
tests/
├── unit/           # fast isolated tests
├── integration/    # pipeline/training/fusion/harness/ablation-runner tests
└── system/         # end-to-end + smoke-script contract
```

## Documentation

| Doc | Contents |
|---|---|
| [docs/proposal.md](docs/proposal.md) | 論文提案全文（Markdown v1.4，繁中）：問題定義、方法、§6.5 消融設計、§6.6 benchmark 對比、§6.6.5 條件對齊硬條款、§12 實作規劃與驗收標準 |
| [docs/proposal.html](docs/proposal.html) | 同一提案的深色主題 HTML 版（v2.4），適合閱讀/列印 |
| [docs/ablations.md](docs/ablations.md) | 消融矩陣／統計協議／runner 使用方式（提案 §6.5） |
| [docs/benchmarks.md](docs/benchmarks.md) | 資料集＋SOTA 基線 registry、tier 策略、M1 驗證清單（提案 §6.6） |
| [docs/datasets.md](docs/datasets.md) | 資料集下載/轉換/對齊：manifest、HF arrow schema、別台機器操作（提案 §6.6.1） |
| [docs/experiment_conditions.md](docs/experiment_conditions.md) | 條件對齊硬條款：對手 condition profiles、機械化檢查、待驗證清單（提案 §6.6.5） |
| [docs/architecture.md](docs/architecture.md) | Module map, data flow, design decisions, stub-vs-real table |
| [docs/proposal_mapping.md](docs/proposal_mapping.md) | Proposal §12 steps / Gates / pitfalls → code locations + status |
| [docs/config.md](docs/config.md) | Config keys, section-mapping rules, starting values |
| [docs/testing.md](docs/testing.md) | Test tiers, how to run, coverage per tier, conventions |
| [docs/roadmap.md](docs/roadmap.md) | M1–M6 plan to real experiments, known debts |

## Honest-status notes

- **Synthetic audio only for now.** `SyntheticTTSBackend` renders deterministic
  tone bursts; `stub_g2p` maps char codes to pseudo-phonemes. Both are clearly
  marked pluggable interfaces (docs/architecture.md §4); real TTS/G2P land in M1.
- **Numbers in configs are starting values**, not results. No performance claims
  are made by this repo yet — Gate 2+ criteria need real training (M2+).
- **cbias harness is a scaffold**, not the cbias toolkit itself (fork point
  documented in `eval/cbias_harness.py` and docs/roadmap.md).

## License

MIT — see [LICENSE](LICENSE).