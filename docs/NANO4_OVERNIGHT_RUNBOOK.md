# nano4 Overnight Runbook — JEPA-Bias v2.3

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
- **GPU efficiency**: request **1–2 GPUs per job** (a 7B backbone fits one H200) and let Slurm pack many small jobs across nodes — do NOT grab 8-GPU nodes for single-GPU work.
- **Login node**: NO GPU; do NOT run compute there; do NOT watch/loop `squeue` (admin lockout) — use `#SBATCH --mail-type=END,FAIL` + checkpointing.
- **No `sudo apt`** — use the uv/conda env (`.venv-gpu` is ready) or miniconda module.
- `srun` interactive jobs are tied to the SSH session (die if it drops); prefer `sbatch` for anything meant to outlive the session.

## Morning checklist (user OTP required)
1. `ssh apoman123@nano4.nchc.org.tw` (OTP). 
2. Check download: `tail -30 /work/apoman123/download.log` — librispeech + aishell1 done? If interrupted, resume: `.venv-gpu/bin/python scripts/download_datasets.py --download --ids librispeech_rare5k,aishell1`.
3. Finish data prep: `--make-vocabs` then `--generate-selfbuilt`.
4. Verify CUDA on a compute node: `srun --account=MST114506 -p dev --gres=gpu:1 --time=00:10:00 .venv-gpu/bin/python -c "import torch;print(torch.cuda.is_available(),torch.cuda.get_device_name(0))"` (or check job 1116071 output).
5. Download/confirm models (Whisper-large-v3, FireRedASR, OSUM, Kimi-Audio) → `/work/apoman123/models`.
6. Write/verify Slurm job scripts, then submit experiments (faithful AFG-Bias bilingual repro + JEPA-Bias multi-backbone): `sbatch --account=MST114506 --partition=8gpus --gpus-per-node=... <script>`.
7. Monitor (squeue sparingly / email). Collect results.
8. Final report: fill the two tables below (cron preps the templates overnight).

## Final-report requirements (user, 2026-12-24) — MUST appear in the final report
- **(a) Main results table** — JEPA-Bias (ours) vs the SOTA baselines, on **OUR datasets**: EN (LibriSpeech rare5k) + ZH (AISHELL-1), **all in ONE table** (metrics: recall / F1 / precision / false-accept / WER / CER as applicable; dark-bg booktabs style consistent with `docs/REPORT_V2_FINAL.html`).
- **(b) AFG-Bias head-to-head** — an explicit answer to: **are we BETTER on precision, recall, false-accept?**

## Honest caveats carried forward
- **KeSpeech unobtainable** (Baidu Pan agreement / no open mirror) → zh training falls back to **AISHELL-1 only (~150h ≈ 9% of the paper's ~1720h scale)** = **deviation #1** (recorded in the plan; report honestly, do not silently downscale claims).
- AFG-Bias English numbers: **none published** (paper is Mandarin) → EN AFG-Bias is an internal fair-comparison baseline (same recipe retrained on English data), no external reference.
- Novelty framing constraint: the defensible contribution is the **calibrated verification gate + target-FPR control**, NOT the JEPA predictive residual (repo's own P4.2 ablation: disc-head carries signal, residual weak/sign-flip).
