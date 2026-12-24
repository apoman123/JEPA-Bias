#!/usr/bin/env bash
#SBATCH --job-name=jepa-data-dl
#SBATCH --account=MST114506
#SBATCH --partition=dev
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --output=/work/apoman123/logs/data_dl_%j.log
#SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=<your-email>   # optional: uncomment to get mail
#
# Data download/prep, resume-safe. dev MaxTime = 1h — the FULL AISHELL-1
# raw corpus (14.51 GB, ~1.5h at ~2.7 MB/s) will NOT finish in one 1h slot:
# RE-SUBMIT this job as many times as needed; every stage skips completed
# work (download_datasets skips converted entries; ws3_aishell_download
# resumes chunks via HTTP range).
#
# NOTE: the detached nohup download from the handoff (log
# /work/apoman123/download.log) may still be running — this job exits
# early instead of double-fetching. Check that log first.
#
# Submit: sbatch --account=MST114506 experiments/slurm/01_data_download.sbatch
set -uo pipefail
REPO=/work/apoman123/JEPA-Bias
PY=$REPO/.venv-gpu/bin/python
cd "$REPO"

# 0) Guard: don't run concurrently with the handoff nohup download.
if pgrep -f "download_datasets.py" >/dev/null 2>&1; then
  echo "WARNING: a download_datasets.py process is already running — exiting"
  echo "to avoid a double fetch. Watch: tail -30 /work/apoman123/download.log"
  echo "Re-submit this job once it finishes."
  exit 0
fi

# 1) Resume/finish dataset fetch (HF arrow conversion; skips done entries):
$PY scripts/download_datasets.py --download --ids librispeech_rare5k,aishell1

# 2) Verify + vocab lists + self-built assets:
$PY scripts/download_datasets.py --verify --ids librispeech_rare5k,aishell1
$PY scripts/download_datasets.py --make-vocabs
$PY scripts/download_datasets.py --generate-selfbuilt

# 3) FULL AISHELL-1 raw corpus (OpenSLR-33). The HF mirror used in step 1
#    is PARTIAL (100/400 speakers); the zh faithful-AFG track + ws3 prep
#    need the complete tree:
if [ ! -d data/raw/aishell1/data_aishell ]; then
  bash scripts/ws3_aishell_download.sh "$REPO/data/raw/aishell1" 8
  $PY scripts/ws3_aishell_prep.py --stage all
fi

# 4) zh hotword lists (1500) + SeACo comparability assets:
$PY scripts/ws3_zh_hotwords.py --n-hotwords 1500

echo "=== data download/prep job finished (re-submit if any stage was cut by the 1h limit) ==="