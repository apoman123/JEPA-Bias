#!/usr/bin/env bash
# V2.0 wave 2: large-N (500/1000) e2e comparison, 3 seeds.
# Prereqs: wave-2a calibration caches (N=500/1000) + wave-1 caches.
# Per-seed workers run in parallel (all cache/result filenames are seed-scoped;
# stage b0 precomputes the seed-independent first-pass hypotheses first).
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2
SEEDS="20261221,20261222,20261223"
NSWEEP="500,1000"
mkdir -p logs

run() {  # run <stage> <logfile> [extra args...]
    local stage="$1" logf="$2"; shift 2
    echo "[v2w2 $(date +%H:%M:%S)] === stage $stage -> $logf ==="
    $PY experiments/run_v2_core.py --stage "$stage" --tag "$TAG" "$@" >> "$logf" 2>&1
    local rc=$?
    echo "[v2w2 $(date +%H:%M:%S)] === stage $stage exit=$rc ==="
    return $rc
}

# score caches for the large-N subsets (fresh GPU scoring; s3 reuse not possible)
# NOTE: run experiments/v2_wave2_score.sh first (parallel per-seed workers);
# this stage is then a cache-load no-op.
run score logs/v2w2_score.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
# seed-independent first-pass hypotheses for the subset sizes
run b0    logs/v2w2_b0.log    --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1

# per-seed e2e workers in parallel
PIDS=()
IFS=',' read -ra SEED_LIST <<< "$SEEDS"
for s in "${SEED_LIST[@]}"; do
    (
        $PY experiments/run_v2_core.py --stage e2e --tag "$TAG" \
            --seeds "$s" --n-sweep "$NSWEEP" >> "logs/v2w2_e2e_${s}.log" 2>&1
        echo "[v2w2 $(date +%H:%M:%S)] e2e seed=$s exit=$?"
    ) &
    PIDS+=($!)
done
RC=0
for p in "${PIDS[@]}"; do
    wait "$p" || RC=1
done
[ $RC -eq 0 ] || { echo "[v2w2] e2e worker failure"; exit 1; }

# full-sweep gate metrics (all N) + merged analysis
run gate-eval logs/v2w2_gate_eval.log --seeds "$SEEDS" --n-sweep "0,100,500,1000" || exit 1
run analyze   logs/v2w2_analyze.log   --seeds "$SEEDS" --n-sweep "0,100,500,1000" || exit 1
echo "[v2w2 $(date +%H:%M:%S)] WAVE2 DONE"