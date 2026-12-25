#!/usr/bin/env bash
#SBATCH --job-name=afgb-en
#SBATCH --account=MST114506
#SBATCH --partition=8gpus
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --output=/work/apoman123/logs/afgb_en_%j.log
#SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=<your-email>   # optional: uncomment to get mail
#
# Faithful AFG-Bias EN track — the SAME language-agnostic recipe (CAR
# Eq.1-2 + HotwordBiasModule gating + sparse-mask logits fusion) retrained
# on English data; frozen Whisper-large-v3 backbone; eval on OUR
# LibriSpeech rare5k harness (N-sweep + anti-FA, seeds 20261221-22-23).
# Stages: cache -> trainproj -> taucal -> trainmod -> alpha -> score ->
#         e2e -> analyze.
#
# PREREQUISITES (verify before submitting):
#   - experiments/data/vocab/train_vocab_en_scale.json + inserted_en_scale
#     + piper_cache (02_data_build job: afgbias_en.py --stage all)
#   - experiments/data/vocab/vocab.json (EN base harness; 02_data_build)
#   - piper voices in experiments/data/piper_models/ (00_setup job)
#   - models/whisper-large-v3 (00_setup job; symlink or JEPA_WHISPER_DIR)
#
# Submit: sbatch --account=MST114506 experiments/slurm/21_afgb_en.sbatch
set -euo pipefail
REPO=/work/apoman123/JEPA-Bias
cd "$REPO"

export JEPA_WHISPER_DIR=/work/apoman123/models/whisper-large-v3
export CUDA_VISIBLE_DEVICES=0

# H200 141GB VRAM policy (plan §6.1): fill VRAM with a LARGE batch (target ~85% util).
# Default 64 (old batch=8 was for the 95GB card). Override: JEPA_BATCH=128 sbatch ...
# After launch, check the job log memory-allocated; scale up if VRAM underused, down if OOM.
JEPA_BATCH="${JEPA_BATCH:-64}"
.venv-gpu/bin/python experiments/run_afgbias_en.py --stage all --batch "$JEPA_BATCH"