#!/usr/bin/env bash
# V2.0 wave-2 score stage, split into 3 parallel per-seed workers.
# Cache files are seed-scoped (e2e_scores_s{seed}_n{N}__v2_{set}.json), so the
# workers cannot race. Idempotent: re-running after caches exist is a no-op.
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2
NSWEEP="500,1000"
mkdir -p logs

PIDS=()
for s in 20261221 20261222 20261223; do
    (
        $PY experiments/run_v2_core.py --stage score --tag "$TAG" \
            --seeds "$s" --n-sweep "$NSWEEP" >> "logs/v2w2s_score_${s}.log" 2>&1
        echo "[v2w2s $(date +%H:%M:%S)] score seed=$s exit=$?"
    ) &
    PIDS+=($!)
done
RC=0
for p in "${PIDS[@]}"; do
    wait "$p" || RC=1
done
echo "[v2w2s $(date +%H:%M:%S)] WAVE2-SCORE DONE rc=$RC"
exit $RC