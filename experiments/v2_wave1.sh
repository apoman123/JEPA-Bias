#!/usr/bin/env bash
# V2.0 wave 1: core gate comparison at N in {0, 100} x 3 seeds.
# All e2e gate scores for N in {0,100} reuse the pivot s3 cache; the only
# fresh GPU work is calibration scoring at N=100 (~25 min) + decoding.
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2
SEEDS="20261221,20261222,20261223"
NSWEEP="0,100"
mkdir -p logs

run() {  # run <stage> <logfile> [extra args...]
    local stage="$1" logf="$2"; shift 2
    echo "[v2w1 $(date +%H:%M:%S)] === stage $stage -> $logf ==="
    $PY experiments/run_v2_core.py --stage "$stage" --tag "$TAG" "$@" >> "$logf" 2>&1
    local rc=$?
    echo "[v2w1 $(date +%H:%M:%S)] === stage $stage exit=$rc ==="
    return $rc
}

run calscore  logs/v2w1_calscore.log  --ns 100 || exit 1
run score     logs/v2w1_score.log     --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run b0        logs/v2w1_b0.log        --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run calibrate logs/v2w1_calibrate.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run gate-eval logs/v2w1_gate_eval.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run smoke     logs/v2w1_smoke.log || exit 1

IFS=',' read -ra SEED_LIST <<< "$SEEDS"
for s in "${SEED_LIST[@]}"; do
    run e2e "logs/v2w1_e2e_${s}.log" --seeds "$s" --n-sweep "$NSWEEP" || exit 1
done

run analyze logs/v2w1_analyze.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
echo "[v2w1 $(date +%H:%M:%S)] WAVE1 DONE"