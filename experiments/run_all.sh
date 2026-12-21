#!/usr/bin/env bash
# Orchestrate the full PreVer-Bias experiment sequence after the data build.
#
# Sequence:
#   1. wait for the data build (inserted/e2e_anti.npz exists)
#   2. verifier v0 full training (Gate 2)
#   3. E2E grid run (N=10, selects alpha_gate)
#   4. E2E N=25 / N=50 runs in parallel (fixed alpha_gate)
#   5. ablation groups A1/A2/A3/A7 in parallel (4 processes, GPU1 shared)
#   6. merge E2E partials
#   7. mining + gate-on-mined + attribution
#   8. HTML report
#
# All GPU work is pinned to CUDA_VISIBLE_DEVICES=1 (project constraint).
# Logs land in logs/orchestrate_*.log; this script's log in logs/orchestrate.log.

set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
PY=.venv-gpu/bin/python
mkdir -p logs

log() { echo "[orchestrate $(date +%H:%M:%S)] $*"; }

fail() { log "FATAL: $*"; exit 1; }

# ---- 1. wait for data build -------------------------------------------------
log "waiting for data build (inserted/e2e_anti.npz)..."
for i in $(seq 1 240); do
    if grep -q "stage insert: done" logs/build_full.log 2>/dev/null; then
        break
    fi
    sleep 30
    if [ "$i" -gt 2 ] && ! pgrep -f "build_experiment_data.py" > /dev/null 2>&1; then
        fail "data build process died (check logs/build_full.log)"
    fi
done
grep -q "stage insert: done" logs/build_full.log || fail "data build did not complete"
log "data build complete"

# ---- 2. verifier v0 training --------------------------------------------------
log "training verifier v0 (4000 steps)..."
$PY experiments/train_verifier_exp.py --steps 4000 > logs/orchestrate_train.log 2>&1 \
    || fail "verifier training failed (see logs/orchestrate_train.log)"
tail -3 logs/orchestrate_train.log
log "training done"

# ---- 3. E2E grid run (N=10 + alpha_gate selection) -----------------------------
log "E2E grid run (N=10, tag=grid)..."
$PY experiments/run_e2e.py --only-n 10 --tag grid > logs/orchestrate_e2e_grid.log 2>&1 \
    || fail "E2E grid run failed (see logs/orchestrate_e2e_grid.log)"
ALPHA_GATE=$($PY -c "import json; print(json.load(open('outputs/experiments/e2e/e2e_results_grid.json'))['alpha_gate'])" 2>/dev/null || echo 0.5)
log "alpha_gate selected: $ALPHA_GATE"

# ---- 4+5. parallel: E2E n25/n50 + ablation groups ------------------------------
log "launching parallel phase: e2e n25/n50 + ablations g0-g3"
$PY experiments/run_e2e.py --only-n 25 --tag n25 --alpha-gate "$ALPHA_GATE" --skip-alpha-grid \
    > logs/orchestrate_e2e_n25.log 2>&1 &
PID_N25=$!
$PY experiments/run_e2e.py --only-n 50 --tag n50 --alpha-gate "$ALPHA_GATE" --skip-alpha-grid \
    > logs/orchestrate_e2e_n50.log 2>&1 &
PID_N50=$!
$PY experiments/run_ablations_real.py --group 0 > logs/orchestrate_abl_g0.log 2>&1 &
PID_G0=$!
$PY experiments/run_ablations_real.py --group 1 > logs/orchestrate_abl_g1.log 2>&1 &
PID_G1=$!
$PY experiments/run_ablations_real.py --group 2 > logs/orchestrate_abl_g2.log 2>&1 &
PID_G2=$!
$PY experiments/run_ablations_real.py --group 3 > logs/orchestrate_abl_g3.log 2>&1 &
PID_G3=$!

FAILED=0
for pid in $PID_N25 $PID_N50 $PID_G0 $PID_G1 $PID_G2 $PID_G3; do
    wait "$pid" || { log "process $pid failed"; FAILED=1; }
done
[ "$FAILED" -eq 0 ] || log "WARNING: some parallel processes failed (continuing with available artifacts)"

# ---- 6. merge E2E ----------------------------------------------------------------
log "merging E2E results"
$PY experiments/run_e2e.py --merge grid,n25,n50 > logs/orchestrate_e2e_merge.log 2>&1 \
    || log "WARNING: merge failed"

# ---- 7. mining + attribution ------------------------------------------------------
log "mining false accepts..."
$PY experiments/run_attribution.py --mine --gate-on-mined > logs/orchestrate_mine.log 2>&1 \
    || log "WARNING: mining failed (continuing)"
log "attribution analysis..."
$PY experiments/run_attribution.py > logs/orchestrate_attr.log 2>&1 \
    || log "WARNING: attribution failed (continuing)"

# ---- 8. report ------------------------------------------------------------------------
log "generating HTML report"
$PY experiments/make_report.py > logs/orchestrate_report.log 2>&1 \
    || fail "report generation failed (see logs/orchestrate_report.log)"
log "ALL DONE: outputs/experiments/report.html"