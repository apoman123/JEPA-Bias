#!/usr/bin/env bash
# Wave-2 harness chain: score -> calscore -> b0 -> calibrate -> gate-eval
# with --disc-space logit (default) and --no-cache (fresh tag-keyed caches).
# Usage: bash experiments/fix2_harness_chain.sh <tag> <checkpoint_dir> <ns> <n_sweep>
set -u
cd ~/JEPA-Bias
TAG=${1:?tag} CKPT=${2:?checkpoint_dir} NS=${3:-100} NSWEEP=${4:-0,100} SEEDS=${5:-20261221}
PY=.venv-gpu/bin/python
LOG="logs/fix2_harness_${TAG}.log"
: > "$LOG"
for stage in score calscore b0 calibrate gate-eval; do
  echo "[fix2-harness ${TAG}] START ${stage} $(date '+%F %T')" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=1 $PY experiments/run_v2_zh.py --stage "$stage" \
      --tag "$TAG" --checkpoint-dir "$CKPT" --ns "$NS" --n-sweep "$NSWEEP" --seeds "$SEEDS" \
      --no-cache --disc-space logit >> "$LOG" 2>&1
  rc=$?
  echo "[fix2-harness ${TAG}] EXIT rc=${rc} ${stage} $(date '+%F %T')" | tee -a "$LOG"
  [ $rc -ne 0 ] && exit $rc
done
echo "[fix2-harness ${TAG}] DONE $(date '+%F %T')" | tee -a "$LOG"
