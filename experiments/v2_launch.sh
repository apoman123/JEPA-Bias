#!/usr/bin/env bash
# V2.0 core experiment orchestration (GPU1 only, per docs/V2_PRECISION_PLAN.md).
#
# Stage order (dependency-safe, resumable via caches):
#   1. verify    : Phase-0 asset checks (P0.1-P0.4) + alpha_gate re-verification
#   2. calscore  : per-N disc+CAR calibration scoring (N in --ns)
#   3. score     : e2e gate-score caches (N=0/100 reuse s3; 500/1000 fresh)
#   4. b0        : seed-independent first-pass hypotheses (once)
#   5. calibrate : fit all gates, write calibration report
#   6. gate-eval : gate-level precision metrics (AUC/FPR@95TPR/ECE/reliability)
#   7. smoke     : skeleton smoke test (P1.4)
#   8. e2e       : per-seed 6-arm comparison (decoding + eval)
#   9. analyze   : merge, tidy CSV, markdown summary, figures, bootstrap CIs
#
# Usage: bash experiments/v2_launch.sh [extra run_v2_core.py args...]
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2
SEEDS="${V2_SEEDS:-20261221,20261222,20261223}"
mkdir -p logs

run() {  # run <stage> <logfile> [extra args...]
    local stage="$1" logf="$2"; shift 2
    echo "[v2 $(date +%H:%M:%S)] === stage $stage -> $logf ==="
    $PY experiments/run_v2_core.py --stage "$stage" --tag "$TAG" "$@" >> "$logf" 2>&1
    local rc=$?
    echo "[v2 $(date +%H:%M:%S)] === stage $stage exit=$rc ==="
    return $rc
}

# 1. Phase-0 verification (skip if report already written and passing)
if [ ! -f "outputs/experiments/v2_core/phase0_verification__${TAG}.json" ]; then
    run verify logs/v2_verify.log || exit 1
fi

# 2-4. calibration scoring + e2e score caches + first-pass hyps
run calscore logs/v2_calscore.log --seeds "$SEEDS" --ns "${V2_NS:-100,500,1000}" || exit 1
run score    logs/v2_score.log    --seeds "$SEEDS" --n-sweep "${V2_NSWEEP:-0,100,500,1000}" || exit 1
run b0       logs/v2_b0.log       --seeds "$SEEDS" --n-sweep "${V2_NSWEEP:-0,100,500,1000}" || exit 1

# 5-7. calibration report + gate metrics + smoke
run calibrate logs/v2_calibrate.log --seeds "$SEEDS" --n-sweep "${V2_NSWEEP:-0,100,500,1000}" || exit 1
run gate-eval logs/v2_gate_eval.log --seeds "$SEEDS" --n-sweep "${V2_NSWEEP:-0,100,500,1000}" || exit 1
run smoke     logs/v2_smoke.log || exit 1

# 8. e2e per seed (sequential seeds; each writes its own results file)
IFS=',' read -ra SEED_LIST <<< "$SEEDS"
for s in "${SEED_LIST[@]}"; do
    run e2e "logs/v2_e2e_${s}.log" --seeds "$s" --n-sweep "${V2_NSWEEP:-0,100,500,1000}" || exit 1
done

# 9. merge + tables + figures
run analyze logs/v2_analyze.log --seeds "$SEEDS" --n-sweep "${V2_NSWEEP:-0,100,500,1000}" || exit 1

echo "[v2 $(date +%H:%M:%S)] DONE: outputs/experiments/v2_core/"