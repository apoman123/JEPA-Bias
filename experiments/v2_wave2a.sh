#!/usr/bin/env bash
# V2.0 wave 2a: large-N calibration scoring (N in {500, 1000}).
# Pure GPU scoring + CPU CAR; writes tag-scoped cache files only, so it can
# run concurrently with wave 1 (different filenames, no races).
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2
mkdir -p logs

run() {  # run <stage> <logfile> [extra args...]
    local stage="$1" logf="$2"; shift 2
    echo "[v2w2a $(date +%H:%M:%S)] === stage $stage -> $logf ==="
    $PY experiments/run_v2_core.py --stage "$stage" --tag "$TAG" "$@" >> "$logf" 2>&1
    local rc=$?
    echo "[v2w2a $(date +%H:%M:%S)] === stage $stage exit=$rc ==="
    return $rc
}

run calscore logs/v2w2a_calscore.log --ns 500,1000 || exit 1
echo "[v2w2a $(date +%H:%M:%S)] WAVE2A DONE (calibration caches ready)"