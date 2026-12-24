#!/usr/bin/env bash
# Chain the faithful AFG-Bias (Whisper) baseline pipeline on GPU1: EN then zh.
# Usage: nohup bash experiments/afgb_launch.sh > outputs/experiments/afgbias_launch.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-gpu/bin/python
export CUDA_VISIBLE_DEVICES=1
for lang in en zh; do
  echo "=== [$lang] cache ==="
  $PY experiments/run_afgbias_baseline.py --lang "$lang" --stage cache
  echo "=== [$lang] train (proj -> tau -> module -> alpha) ==="
  $PY experiments/run_afgbias_baseline.py --lang "$lang" --stage train
  echo "=== [$lang] score (CAR top-K per seed/N) ==="
  $PY experiments/run_afgbias_baseline.py --lang "$lang" --stage score
  echo "=== [$lang] e2e (decode + evaluate) ==="
  $PY experiments/run_afgbias_baseline.py --lang "$lang" --stage e2e
done
$PY experiments/run_afgbias_baseline.py --lang en --stage analyze
$PY experiments/run_afgbias_baseline.py --lang zh --stage analyze
echo "AFG pipeline complete"