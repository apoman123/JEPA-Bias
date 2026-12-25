#!/usr/bin/env bash
#SBATCH --job-name=afgb-zh-firered
#SBATCH --account=MST114506
#SBATCH --partition=8gpus
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --output=/work/apoman123/logs/afgb_zh_%j.log
#SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=<your-email>   # optional: uncomment to get mail
#
# Faithful AFG-Bias ZH track — FireRedASR-LLM-L native adapter space,
# AISHELL-1 TRAIN-only training (deviation #1: KeSpeech unobtainable).
# Stages: smoke -> carprobe -> cache -> train -> eval -> analyze.
# VRAM: LLM-L ~20GB class — fits ONE H200 comfortably.
#
# PREREQUISITES (verify before submitting):
#   - data/raw/aishell1/data_aishell COMPLETE (400 speaker dirs; 01 job)
#   - data/vocabs/seaco_aishell1 present (ws3_zh_hotwords.py; 01 job)
#   - experiments/data/inserted_zh present (02_data_build job)
#   - models at /work/apoman123/models/FireRedASR-LLM-L
#     (+ Qwen2-7B-Instruct INSIDE it; 00_setup job)
#   - /work/apoman123/FireRedASR cloned (00_setup job)
#
# If cache/train approaches the 2-day max: shard the cache stage across
# multiple 1-GPU jobs (--shard-size/--shard-offset/--shard-stride).
#
# Submit: sbatch --account=MST114506 experiments/slurm/20_afgb_zh_firered.sbatch
set -euo pipefail
REPO=/work/apoman123/JEPA-Bias
cd "$REPO"

export JEPA_FR_MODEL_DIR=/work/apoman123/models/FireRedASR-LLM-L
export JEPA_AISH_ROOT=$REPO/data/raw/aishell1/data_aishell
export JEPA_SEACO_VOCAB=$REPO/data/vocabs/seaco_aishell1
export PYTHONPATH=/work/apoman123/FireRedASR
export CUDA_VISIBLE_DEVICES=0

# H200 141GB VRAM policy (plan §6.1): fill VRAM with a LARGE batch (target ~85% util).
# Default 64 (8x the old batch=8, which was for the 95GB card). Override w/o editing:
#   JEPA_BATCH=128 sbatch --account=MST114506 experiments/slurm/20_afgb_zh_firered.sbatch
# After launch, check the job log for memory-allocated; scale up if VRAM underused, down if OOM.
JEPA_BATCH="${JEPA_BATCH:-64}"
.venv-gpu/bin/python experiments/run_afgbias_firered.py --stage all --batch "$JEPA_BATCH"