#!/usr/bin/env bash
# WS3 S3.3 bilingual zh chain orchestration -- GPU0 variant (2026-12-23).
#
# User directive 2026-12-23: run the WS3 zh GPU stages on GPU0 IN PARALLEL
# with the sibling WS2 chain (which stays on GPU1), under HARD protection
# of the Qwen4-35B basalt serve on GPU0 (不要影響到 GPU0 原本的工作):
#
#   * experiments/ws3_gpu0_serve_guard.py runs as a background watchdog for
#     the whole chain. It polls every 15 s and SIGSTOPs the current WS3
#     stage whenever the serve shows activity (CPU jiffies spike / VRAM
#     growth / GPU0 free-VRAM floor breach), SIGCONTs it once the serve is
#     idle again, and SIGKILLs the stage as a hard backstop if free VRAM
#     drops below the kill floor (stop does not release VRAM).
#   * Every stage is gated by a pre-stage serve probe (guard --once) and
#     bracketed by pre/post serve-state logs (user requirement (b)).
#   * VRAM budget: WS3 stages observe ~4-7 GB peak (Whisper-large-v3 + zh
#     verifier); GPU0 has ~38 GB free. Pause floor 15 GB / kill floor 8 GB
#     free never trigger from WS3 alone -- they only fire if the SERVE
#     grows, which is exactly the "serve needs room" signal.
#
# Stage order is identical to experiments/v2_zh_launch.sh (GPU1 variant,
# kept for reference); all stages are cache-backed and resumable, so the
# already-completed build/train/verify/calscore stages re-run fast from
# cache on the server.
#
# Usage: bash experiments/v2_zh_launch_gpu0.sh
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2zh
SEEDS="${V2_ZH_SEEDS:-20261221,20261222,20261223}"
NSWEEP="${V2_ZH_NSWEEP:-0,100}"
PID_FILE=logs/.v2_zh_gpu0_stage.pid
GUARD_LOG=logs/v2_zh_gpu0_guard.log
mkdir -p logs

# --- serve-protection watchdog (whole chain) -------------------------------
$PY experiments/ws3_gpu0_serve_guard.py --pid-file "$PID_FILE" \
    --log "$GUARD_LOG" --poll 15 &
GUARD_PID=$!
cleanup() { kill "$GUARD_PID" 2>/dev/null || true; rm -f "$PID_FILE"; }
trap cleanup EXIT INT TERM

guard_probe() { $PY experiments/ws3_gpu0_serve_guard.py \
    --pid-file "$PID_FILE" --once 2>/dev/null; }

wait_serve_idle() {  # pre-stage gate: serve must look idle (cap 3600 s)
    local waited=0 st
    while [ "$waited" -lt 3600 ]; do
        st=$(guard_probe)
        case "$st" in OK*) return 0 ;; esac
        echo "[zh0 $(date +%H:%M:%S)] serve busy ($st); waiting 60 s..."
        sleep 60; waited=$((waited + 60))
    done
    echo "[zh0 $(date +%H:%M:%S)] WARNING: serve busy after ${waited}s;" \
         "proceeding (in-flight guard remains active)"
}

run() {  # run <stage> <logfile> [extra args...]
    local stage="$1" logf="$2"; shift 2
    echo "[zh0 $(date +%H:%M:%S)] === stage $stage -> $logf ==="
    echo "[zh0 $(date +%H:%M:%S)] pre-stage serve: $(guard_probe)"
    wait_serve_idle
    $PY experiments/run_v2_zh.py --stage "$stage" --tag "$TAG" "$@" >> "$logf" 2>&1 &
    local pid=$!
    echo "$pid" > "$PID_FILE"
    wait "$pid"; local rc=$?
    rm -f "$PID_FILE"
    echo "[zh0 $(date +%H:%M:%S)] post-stage serve: $(guard_probe)"
    echo "[zh0 $(date +%H:%M:%S)] === stage $stage exit=$rc ==="
    return $rc
}

# 0a. Insertion sets (CPU): idempotent; npz files already on server.
echo "[zh0 $(date +%H:%M:%S)] === stage build:insert -> logs/v2_zh_build.log ==="
$PY experiments/build_experiment_data_zh.py --stage insert >> logs/v2_zh_build.log 2>&1
echo "[zh0 $(date +%H:%M:%S)] === stage build:insert exit=$? ==="
[ -f experiments/data/inserted_zh/train.npz ] \
    || { echo "FATAL: inserted_zh/train.npz missing after build"; exit 1; }

# 1. zh verifier training (skip when the checkpoint already exists).
if [ ! -f outputs/experiments/verifier_zh_p1/checkpoint.pt ]; then
    wait_serve_idle
    echo "[zh0 $(date +%H:%M:%S)] === stage train -> logs/v2_zh_train.log ==="
    $PY experiments/train_verifier_zh.py >> logs/v2_zh_train.log 2>&1 &
    TRAIN_PID=$!
    echo "$TRAIN_PID" > "$PID_FILE"
    wait "$TRAIN_PID"; TRAIN_RC=$?
    rm -f "$PID_FILE"
    echo "[zh0 $(date +%H:%M:%S)] === stage train exit=$TRAIN_RC ==="
    [ "$TRAIN_RC" -eq 0 ] || exit 1
fi

# 0b. pivot_cal + CAR templates (CPU; cached).
echo "[zh0 $(date +%H:%M:%S)] === stage build:pivot_cal+templates -> logs/v2_zh_build.log ==="
$PY experiments/build_experiment_data_zh.py --stage pivot_cal >> logs/v2_zh_build.log 2>&1
echo "[zh0 $(date +%H:%M:%S)] === stage build:pivot_cal exit=$? ==="
$PY experiments/build_experiment_data_zh.py --stage templates >> logs/v2_zh_build.log 2>&1
echo "[zh0 $(date +%H:%M:%S)] === stage build:templates exit=$? ==="

# 2. Phase-0 verification (light GPU: 5-item disc rescore).
run verify logs/v2_zh_verify.log || exit 1

# 3-5. calibration scoring + e2e score caches + first-pass hyps (GPU-heavy).
run calscore logs/v2_zh_calscore.log --seeds "$SEEDS" --ns "${V2_ZH_NS:-100}" || exit 1
run score    logs/v2_zh_score.log    --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run b0       logs/v2_zh_b0.log       --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1

# 6-8. calibration report + gate metrics + smoke (smoke decodes: GPU).
run calibrate logs/v2_zh_calibrate.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run gate-eval logs/v2_zh_gate_eval.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run smoke     logs/v2_zh_smoke.log || exit 1

# 9. e2e per seed (sequential seeds; each writes its own results file).
IFS=',' read -ra SEED_LIST <<< "$SEEDS"
for s in "${SEED_LIST[@]}"; do
    run e2e "logs/v2_zh_e2e_${s}.log" --seeds "$s" --n-sweep "$NSWEEP" || exit 1
done

# 10-11. merge + tables + bilingual comparison (CPU).
run analyze logs/v2_zh_analyze.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1
run compare logs/v2_zh_compare.log --seeds "$SEEDS" --n-sweep "$NSWEEP" || exit 1

echo "[zh0 $(date +%H:%M:%S)] DONE: outputs/experiments/v2_ws3_bilingual/"