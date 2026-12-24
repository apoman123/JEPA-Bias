#!/usr/bin/env bash
#SBATCH --job-name=jepa-data-build
#SBATCH --account=MST114506
#SBATCH --partition=8gpus
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --output=/work/apoman123/logs/data_build_%j.log
#SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=<your-email>   # optional: uncomment to get mail
#
# CPU-only insertion/TTS data build (no GPU requested). If the 8gpus
# partition queues CPU-only jobs oddly, the same commands can run on the
# login node via nohup (they are CPU-only) — your call in the morning.
#
# PREREQUISITES (from 00_setup_login_node.sh + 01_data_download.sbatch):
#   - data/hf/librispeech_rare5k + data/hf/aishell1 (arrow) present
#   - piper voices in experiments/data/piper_models/
#
# Submit: sbatch --account=MST114506 experiments/slurm/02_data_build.sbatch
set -uo pipefail
REPO=/work/apoman123/JEPA-Bias
PY=$REPO/.venv-gpu/bin/python
cd "$REPO"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

log() { echo "[data-build $(date '+%F %T')] $*"; }

# 1) EN base harness data (insertion + e2e pos/anti sets, 5 piper voices):
log "EN base insertion build ..."
$PY experiments/build_experiment_data.py --stage all || log "FAILED: EN base build"

# 2) EN SCALE training pool (~4.7k rare-domain words; HARD assertion:
#    train vocab disjoint from eval target blocks):
log "EN scale vocab + insertion build ..."
$PY experiments/afgbias_en.py --stage all --n-items 9400 --seed 20261224 \
  || log "FAILED: EN scale build"

# 3) zh insertion sets (piper huayan anchor + edge-tts train voices;
#    if edge-tts is network-blocked, note the deviation — piper anchor
#    still renders):
log "zh insertion build ..."
$PY experiments/build_experiment_data_zh.py --stage all || log "FAILED: zh build"

log "data build job finished — check the log above for FAILED stages"