# nano4 Slurm job scripts — JEPA-Bias v2.3 pivot

Turnkey scripts for the nano4 (NCHC H200) runs. **Written overnight
2026-12-24 by the local-only cron backstop; NOTHING here has been executed
on nano4** (login requires the user's password + OTP). Cluster state at
handoff: `docs/NANO4_OVERNIGHT_RUNBOOK.md`; morning checklist:
`docs/OVERNIGHT_LOG.md`.

## Hard constraints (from the runbook — learned the hard way)

- **EVERY** Slurm command needs `--account=MST114506` (srun/sbatch/salloc),
  else `ERROR: No project ID was assigned`.
- Partitions: `dev` (MaxTime **1h**), `8gpus` / `16gpus` (**2 days**).
  All nodes = 8× H200 (141GB), 112 CPUs.
- Request **1–2 GPUs per job**; never grab 8-GPU nodes for single-GPU work.
- Login node: NO GPU; no compute there; no `squeue` watch loops (admin
  lockout) — use `#SBATCH --mail-type=END,FAIL` + checkpointing.
- `sbatch` (not `srun`) for anything that must outlive the SSH session.

## Order of operations (morning, after `ssh` + OTP)

| # | script | what | where |
|---|--------|------|-------|
| 0 | `00_setup_login_node.sh` | models (HF) + FireRedASR/SeACo repos + piper voices | login node (CPU/network only) |
| 1 | `10_cuda_smoke.sbatch` | verify `torch.cuda` on a compute node (or just read queued job **1116071**) | dev, 1 GPU |
| 2 | `01_data_download.sbatch` | resume/finish dataset download + vocabs + selfbuilt + SeACo hotwords + FULL AISHELL-1 raw corpus | dev (resume-safe; re-submit) |
| 3 | `02_data_build.sbatch` | insertion sets: EN base + EN scale (~4.7k words) + zh | 8gpus, CPU-only |
| 4 | `20_afgb_zh_firered.sbatch` | faithful AFG-Bias ZH track (FireRedASR-LLM-L) | 8gpus, 1 GPU |
| 5 | `21_afgb_en.sbatch` | faithful AFG-Bias EN track (Whisper-large-v3, same recipe retrained) | 8gpus, 1 GPU |
| — | `30_jepa_multibackbone.sbatch.tmpl` | WS-B JEPA × new backbones — **BLOCKED**: injection-layer code (plan B1.1/B1.2) not implemented yet | — |

The dataset download was already RUNNING detached when the user logged off
(nohup, log `/work/apoman123/download.log`) — check that log FIRST;
`01_data_download.sbatch` is resume-safe and skips completed conversions.

## Env overrides (added overnight; defaults = original dev server)

| env var | default | nano4 value (set by the sbatch scripts) |
|---|---|---|
| `JEPA_FR_MODEL_DIR` | `/data/apoman/models/FireRedASR-LLM-L` | `/work/apoman123/models/FireRedASR-LLM-L` |
| `JEPA_AISH_ROOT` | `/home/apoman/JEPA-Bias/data/raw/aishell1/data_aishell` | `<repo>/data/raw/aishell1/data_aishell` |
| `JEPA_SEACO_VOCAB` | `/home/apoman/JEPA-Bias/data/vocabs/seaco_aishell1` | `<repo>/data/vocabs/seaco_aishell1` |
| `JEPA_WHISPER_DIR` | `<repo>/models/whisper-large-v3` | `/work/apoman123/models/whisper-large-v3` |

No code edits needed on nano4 — export the env vars (the scripts do).

## Known gaps — verify in the morning, do NOT assume

1. **AISHELL-1 completeness**: the HF mirror (`AISHELL/AISHELL-1`) is PARTIAL
   (100/400 speakers). The zh faithful-AFG track needs the FULL OpenSLR-33
   corpus: `scripts/ws3_aishell_download.sh` (14.51 GB, ~1.5h at measured
   ~2.7 MB/s — expect MULTIPLE dev-partition submissions; chunks resume via
   HTTP range) + `scripts/ws3_aishell_prep.py`. `01_data_download.sbatch`
   chains both. Verify before job 20: 400 speaker dirs under
   `data/raw/aishell1/data_aishell/wav/`, and post-prep row count ≈ 141,600.
2. **JEPA encoder / disc-head checkpoints are NOT in this repo** (~57M
   encoder + heads, trained on the old server). A same-harness JEPA rerun on
   nano4 needs the checkpoints transferred first; otherwise the JEPA side of
   the headline table uses the existing WS1/WS3 anchors (clearly labeled —
   plan says WS1/WS3/WS4 results are valid and need no rerun).
3. **edge-tts** (zh insertion train voices) needs outbound network to
   Microsoft; if blocked, the piper `zh_CN-huayan-medium` anchor still
   renders (single-voice deviation — already documented precedent: WS7).
4. **FireRedASR deps**: the zh runner needs `PYTHONPATH=/work/apoman123/
   FireRedASR` (set by job 20). If the backbone import fails on first smoke,
   install the FireRedASR repo's requirements into `.venv-gpu`
   (`uv pip install ...`) — the code path is proven on the old server
   (carprobe retr@5=0.950), the nano4 env is not yet proven.
5. **OSUM / Kimi-Audio / FireRedASR-AED-L** downloads are STRETCH (plan R4:
   minimum viable versatility = FireRedASR + Whisper). Commented out in
   `00_setup_login_node.sh`.
6. **Long stages**: if the zh `cache`/`train` stages approach the 2-day
   partition max, shard the cache (`--shard-size/--shard-offset/--shard-stride`
   on `run_afgbias_firered.py`) across multiple 1-GPU jobs.

## Filling the final report after the runs

1. Collect `outputs/experiments/afgbias_en/` + `outputs/experiments/
   afgbias_firered/` artifacts (+ JEPA anchor numbers from WS1/WS3 or a
   nano4 rerun).
2. Write `outputs/experiments/final_v23/final_headline__v23.json` — schema
   documented in `scripts/ws6_build_final_report.py` (comment block above
   `MAIN_TABLE_METHODS`).
3. Rebuild: `python3 scripts/ws6_build_final_report.py --artifacts-dir
   outputs/experiments --out docs/REPORT_V2_FINAL.html` → §F tables fill
   mechanically. Never hand-edit the HTML; never mix protocols in one cell.