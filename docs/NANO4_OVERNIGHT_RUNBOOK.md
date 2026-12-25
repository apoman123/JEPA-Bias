# nano4 Overnight Runbook — JEPA-Bias v2.3

> **⚠️ UPDATE 2026-12-25 ~21:30：nano4 停用（OTP 连续失败）— 工作转回本地 server**：`ssh apoman@192.168.39.171`（key auth、host `551a-t`）、GPU1 = RTX PRO 6000 Blackwell 97887 MiB（GPU0 = Qwen4 serve，勿动）。WS-A zh/en tracks 已跑（详见 plan 页首「Pivot 2026-12-25」）；logs `~/JEPA-Bias/logs/afgb_{zh,en}_run.log`；监控 = `ssh apoman@192.168.39.171 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; tail ~/JEPA-Bias/logs/afgb_zh_run.log ~/JEPA-Bias/logs/afgb_en_run.log'`。nano4 残留作业（1122112/1122231/1122232/1122233）无法 scancel（无 OTP）— 使用者可自行处理。以下 nano4 内容保留作历史记录。

> Created 2026-12-24 ~22:00 CST. User logged off; overnight cron `2c8b51322d11` active (every 60m × 12, first fire ~22:51).
> Purpose: persistent record of nano4 state + the morning checklist + the user's final-report requirements, so the user / cron / future sessions can resume fast.

## ⚠️ HARD CONSTRAINT — nano4 needs the user's OTP
- nano4 login = `ssh apoman123@nano4.nchc.org.tw` → interactive **password + OTP (one-time code on the user's phone / IDExpert app)**.
- The **cron runs in a fresh autonomous session → it CANNOT complete OTP → it cannot reach nano4 overnight.**
- => Overnight, only **detached** nano4 work proceeds (the nohup download). All interactive nano4 execution/monitoring resumes **when the user returns (OTP)**.
- The cron therefore does LOCAL work only (report templates, plan tracking, git sync, logging). It must NOT fabricate nano4 status/results.

## Current nano4 state (as of handoff)
- **Repo**: `/work/apoman123/JEPA-Bias` (cloned from github.com/apoman123/JEPA-Bias; `/work/apoman123` is the writable project dir on the 3.8P-free `/work`).
- **Env** (`.venv-gpu`, built with uv): **Python 3.12.16 + torch 2.11.0+cu128 (CUDA 12.8)** + deps (numpy/datasets/soundfile/pypinyin/huggingface-hub/jieba/pytest) + `jepa_bias` package — **imports verified OK** on the login node. (Matches the known-good local-server env.)
- **Data download**: RUNNING detached — `nohup` **PID 3772669**, log `/work/apoman123/download.log`. Fetching `librispeech_rare5k` (openslr/librispeech_asr, 129 files: test-clean/dev-clean/test-other + train.100 vocab + train.360/500 pretrain) then `aishell1`. Resumable (`--download --ids ...` re-runs skip converted).
  - STILL TODO after download: `--make-vocabs` (Rare5k + AISHELL hotword lists) and `--generate-selfbuilt` (homophone stress + anti-context + noise/RIR).
- **CUDA smoke test**: `srun` job **1116071** (dev partition, 1×H200) queued — verifies `torch.cuda.is_available()` on a compute node. **Check its result** (login node has NO GPU, so CUDA was not yet confirmed).
- **Models NOT yet downloaded**: Whisper-large-v3, FireRedASR (FireRedTeam), OSUM (ASLP-lab), Kimi-Audio (MoonshotAI) — needed by the experiments. Confirm whether experiment scripts auto-download (HF hub) or require an explicit fetch to `/work/apoman123/models`.
- **gh CLI**: installed (`/work/apoman123/bin/gh`, v2.108.0) + **logged in as apoman123** (git credential helper set; token in `~/.config/gh/`). Git push/pull from nano4 works.

## CRITICAL flags (learned the hard way)
- **EVERY Slurm command REQUIRES `--account=MST114506`** (srun/sbatch/salloc). Omitting it → `ERROR: No project ID was assigned`. (Project name: 子流型分解於多模態多任務電腦視覺基礎模型之研究; SU_BALANCE ~48828.)
- **Partitions**: `dev` (MaxTime **1h**), `8gpus` (**2 days**), `16gpus` (**2 days**). All nodes = **8× H200 (141GB each)**, 112 CPUs, ~1.9TB RAM; 149 nodes total.
- **GPU efficiency (job shape)**: request **1–2 GPUs per job** (a 7B backbone fits one H200) and let Slurm pack many small jobs across nodes — do NOT grab 8-GPU nodes for single-GPU work.
- **⭐ H200 VRAM/batch policy (plan §6.1 — user directive 2026-12-25)**: H200 = **141GB VRAM**. **Scale batch sizes UP to fill VRAM (target ~85% util ≈ 115–125GB)** — the runners' `--batch` default of **8** was tuned for the old 95GB RTX PRO 6000 and wastes ~80% of an H200 (slow training = burning SU balance). Slurm scripts `20`/`21` now pass `--batch ${JEPA_BATCH:-64}`; raise (`JEPA_BATCH=128`/`256` sbatch …) or lower (on OOM) after watching `nvidia-smi` / memory-allocated in the job log. Applies to **training AND decode/eval** batches. Low VRAM util = wasted money.
- **Login node**: NO GPU; do NOT run compute there; do NOT watch/loop `squeue` (admin lockout) — use `#SBATCH --mail-type=END,FAIL` + checkpointing.
- **No `sudo apt`** — use the uv/conda env (`.venv-gpu` is ready) or miniconda module.
- `srun` interactive jobs are tied to the SSH session (die if it drops); prefer `sbatch` for anything meant to outlive the session.

## Morning checklist (user OTP required)
1. `ssh apoman123@nano4.nchc.org.tw` (OTP). 
2. Check download: `tail -30 /work/apoman123/download.log` — librispeech + aishell1 done? If interrupted, resume: `.venv-gpu/bin/python scripts/download_datasets.py --download --ids librispeech_rare5k,aishell1`.
3. Finish data prep: `--make-vocabs` then `--generate-selfbuilt`.
4. Verify CUDA on a compute node: `srun --account=MST114506 -p dev --gres=gpu:1 --time=00:10:00 .venv-gpu/bin/python -c "import torch;print(torch.cuda.is_available(),torch.cuda.get_device_name(0))"` (or check job 1116071 output).
5. Download/confirm models (Whisper-large-v3, FireRedASR, OSUM, Kimi-Audio) → `/work/apoman123/models`. **Overnight update**: `experiments/slurm/00_setup_login_node.sh` now automates this (HF downloads + FireRedASR/SeACo repos + piper voices) — run it instead of doing this by hand.
6. Submit experiments with the committed turnkey scripts: `experiments/slurm/` (README + `01_data_download` → `02_data_build` → `20_afgb_zh_firered` / `21_afgb_en`; WS-B JEPA multi-backbone is BLOCKED pending injection-layer code B1.1/B1.2 — see `30_jepa_multibackbone.sbatch.tmpl`). Submit form: `sbatch --account=MST114506 experiments/slurm/<script>`.
7. Monitor (squeue sparingly / email). Collect results.
8. Final report: fill the two tables below (cron preps the templates overnight).

## Final-report requirements (user, 2026-12-24) — MUST appear in the final report
- **(a) Main results table** — JEPA-Bias (ours) vs the SOTA baselines, on **OUR datasets**: EN (LibriSpeech rare5k) + ZH (AISHELL-1), **all in ONE table** (metrics: recall / F1 / precision / false-accept / WER / CER as applicable; dark-bg booktabs style consistent with `docs/REPORT_V2_FINAL.html`).
- **(b) AFG-Bias head-to-head** — an explicit answer to: **are we BETTER on precision, recall, false-accept?**

## Overnight prep (2026-12-24 cron backstop, local+git only — nano4 NOT touched)
- **Final-report templates are BUILT**: `scripts/ws6_build_final_report.py` renders §F — (a) bilingual
  main results table + (b) AFG-Bias head-to-head, ready-to-fill. Optional artifact
  `outputs/experiments/final_v23/final_headline__v23.json` fills real numbers; absent → ⟨pending⟩
  placeholders (no fabricated numbers). Rebuild command is in the report (§F) and
  `experiments/slurm/README.md`.
- **Turnkey nano4 scripts committed**: `experiments/slurm/` (README, `00_setup_login_node.sh`,
  `10_cuda_smoke.sbatch`, `01_data_download.sbatch`, `02_data_build.sbatch`,
  `20_afgb_zh_firered.sbatch`, `21_afgb_en.sbatch`, `30_jepa_multibackbone.sbatch.tmpl`).
- **Runner path env overrides** (backward compatible; defaults unchanged): `JEPA_FR_MODEL_DIR`,
  `JEPA_AISH_ROOT`, `JEPA_SEACO_VOCAB` (`run_afgbias_firered.py`), `JEPA_WHISPER_DIR`
  (`run_afgbias_en.py`). The sbatch scripts export the nano4 values.
- **Detached download (PID 3772669) + CUDA job 1116071 status: UNVERIFIABLE overnight** (OTP
  wall). Verify in the morning: `tail -30 /work/apoman123/download.log`, `sacct -j 1116071`.
- Honest log + exact morning checklist: `docs/OVERNIGHT_LOG.md`.

## Honest caveats carried forward
- **KeSpeech unobtainable** (Baidu Pan agreement / no open mirror) → zh training falls back to **AISHELL-1 only (~150h ≈ 9% of the paper's ~1720h scale)** = **deviation #1** (recorded in the plan; report honestly, do not silently downscale claims).
- AFG-Bias English numbers: **none published** (paper is Mandarin) → EN AFG-Bias is an internal fair-comparison baseline (same recipe retrained on English data), no external reference.
- Novelty framing constraint: the defensible contribution is the **calibrated verification gate + target-FPR control**, NOT the JEPA predictive residual (repo's own P4.2 ablation: disc-head carries signal, residual weak/sign-flip).
