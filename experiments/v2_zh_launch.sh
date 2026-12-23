#!/usr/bin/env bash
# WS3 S3.3 bilingual zh chain orchestration (GPU1 only).
#
# GPU1 is SHARED with sibling WS2/phase4 jobs: every GPU-heavy stage first
# waits for GPU1 to show no other compute apps (60-min cap, then proceeds
# with a logged warning -- the card has 96 GB and the zh jobs are small).
#
# Stage order (dependency-safe, resumable via caches):
#   0. build    : inserted_zh/{train,gate,e2e_pos,e2e_anti,pivot_cal} + CAR
#                 templates (CPU/network; TTS pools already rendered)
#   1. train    : zh verifier, config-matched to verifier_p1_improved (GPU)
#   2. verify   : Phase-0 asset checks (isolation, spans, templates, TTS)
#   3. calscore : zh calibration scoring (single + per-N + hybrid 21-cand)
#   4. score    : e2e gate-score caches per seed x N
#   5. b0       : seed-independent first-pass hypotheses (once)
#   6. calibrate: fit all gates, write calibration report
#   7. gate-eval: gate-level precision metrics (AUC/FPR@95TPR/ECE)
#   8. smoke    : skeleton smoke test (P1.4 analog)
#   9. e2e      : per-seed 6-arm comparison (decoding + zh eval)
#  10. analyze  : merge, tidy CSV, markdown summary, bootstrap CIs
#  11. compare  : EN-vs-zh bilingual comparison table
#
# Usage: bash experiments/v2_zh_launch.sh
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2zh
SEEDS="${V2_ZH_SEEDS:-20261221,20261222,20261223}"
NSWEEP="${V2_ZH_NSWEEP:-0,100}"
mkdir -p logs

wait_gpu() {  # wait until GPU1 has no other compute apps (cap 3600 s)
    local waited=0 busy
    while [ "$waited" -lt 3600 ]; do
        busy=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
        [ "$busy" -eq 0 ] && return 0
        echo "[zh $(date +%H:%M:%S)] GPU1 busy ($busy app(s)); waiting 60 s..."
        sleep 60; waited=$((waited + 60))
    done
    echo "[zh $(date +%H:%M:%S)] WARNING: GPU1 still busy after ${waited}s; proceeding"
}

run() {  # run <stage> <logfile> [extra args...]
    local stage="$1" logf="$2"; shift 2
    echo "[zh $(date +%H:%M:%S)] === stage $stage -> $logf ==="
    $PY experiments/run_v2_zh.py --stage "$stage" --tag "$TAG" "$@" >> "$logf" 2>&1
    local rc=$?
    echo "[zh $(date +%H:%M:%S)] === stage $stage exit=$rc ==="
    return $rc
}

# 0a. Insertion sets (CPU): train/gate first -- the verifier trainer needs
#     only these; e2e_pos/e2e_anti come along in the same stage.
echo "[zh $(date +%H:%M:%S)] === stage build:insert -> logs/v2_zh_build.log ==="
$PY experiments/build_experiment_data_zh.py --stage insert >> logs/v2_zh_build.log 2>&1
echo "[zh $(date +%H:%M:%S)] === stage build:insert exit=$? ==="
[ -f experiments/data/inserted_zh/train.npz ] \
    || { echo "FATAL: inserted_zh/train.npz missing after build"; exit 1; }

# 1. zh verifier training (GPU; skip when the checkpoint already exists).
#    Started in the background so the CPU-only pivot_cal/templates build can
#    overlap with it (the trainer is GPU-bound once its batches are built).
TRAIN_PID=""
if [ ! -f outputs/experiments/verifier_zh_p1/checkpoint.pt ]; then
    wait_gpu
    echo "[zh $(date +%H:%M:%S)] === stage train -> logs/v2_zh_train.log ==="
    $PY experiments/train_verifier_zh.py >> logs/v2_zh_train.log 2>&1 &
    TRAIN_PID=$!
fi

# 0b. pivot_cal + CAR templates (CPU; overlaps with training above)
echo "[zh $(date +%H:%M:%S)] === stage build:pivot_cal+templates -> logs/v2_zh_build.log ==="
$PY experiments/build_experiment_data_zh.py --stage pivot_cal >> logs/v2_zh_build.log 2>&1
echo "[zh $(date +%H:%M:%S)] === stage build:pivot_cal exit=$? ==="
$PY experiments/build_experiment_data_zh.py --stage templates >> logs/v2_zh_build.log 2>&1
echo "[zh $(date +%H:%M:%S)] === stage build:templates exit=$? ==="
if [ -n "$TRAIN_PID" ]; then
    wait "$TRAIN_PID"; TRAIN_RC=$?
    echo "[zh $(date +%H:%M:%S)] === stage train exit=$TRAIN_RC ==="
    [ "$TRAIN_RC" -eq 0 ] || exit 1
fi

# 2. Phase-0 verification (light GPU: 5-item disc rescore)
run verify logs/v2_zh_verify.log || exit 1

# 3-5. calibration scoring + e2e score caches + first-pass hyps (GPU-heavy)
wait_gpu
run calscore logs/v2_zh_calscore.log --seeds "$SEEDS" --ns "${V2_ZH_NS:-100}" || exit 1
wait_gpu
run score    logs/v2_zh_score.log    --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
wait_gpu
run b0       logs/v2_zh_b0.log       --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1

# 6-8. calibration report + gate metrics + smoke (smoke decodes: GPU)
run calibrate logs/v2_zh_calibrate.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run gate-eval logs/v2_zh_gate_eval.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
wait_gpu
run smoke     logs/v2_zh_smoke.log || exit 1

# 9. e2e per seed (sequential seeds; each writes its own results file)
IFS=',' read -ra SEED_LIST <<< "$SEEDS"
for s in "${SEED_LIST[@]}"; do
    wait_gpu
    run e2e "logs/v2_zh_e2e_${s}.log" --seeds "$s" --n-sweep "$NSWEEP" || exit 1
done

# 10-11. merge + tables + bilingual comparison (CPU)
run analyze logs/v2_zh_analyze.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run compare logs/v2_zh_compare.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1

echo "[zh $(date +%H:%M:%S)] DONE: outputs/experiments/v2_ws3_bilingual/"