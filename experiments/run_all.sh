#!/usr/bin/env bash
# Orchestrate the full PreVer-Bias experiment sequence after the data build.
#
# Sequence (idempotent — safe to restart at any point):
#   1. wait for the data build (inserted/e2e_anti.npz + build log final line)
#   2. verifier v0 full training (Gate 2): reuse a running/finished run
#   3. E2E grid run (N=10, selects alpha_gate)
#   4. E2E N=25 / N=50 runs in parallel (fixed alpha_gate)
#   5. ablation groups A1/A2/A3/A7 in parallel (SKIP_ABLATIONS=1 to skip —
#      e.g. when they were launched manually ahead of schedule)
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
log "waiting for data build..."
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

# ---- 2. verifier v0 training (idempotent) ------------------------------------
GATE2_JSON=outputs/experiments/verifier_v0/gate2_results.json
if pgrep -f "train_verifier_exp.py" > /dev/null 2>&1; then
    # a training run is in flight (it will (re)write the artifacts — a stale
    # gate2_results.json from an earlier smoke run does NOT count)
    log "training already running — waiting for it to finish..."
    for i in $(seq 1 180); do
        pgrep -f "train_verifier_exp.py" > /dev/null 2>&1 || break
        sleep 30
    done
    [ -f "$GATE2_JSON" ] || fail "external training died (check logs/orchestrate_train.log)"
    log "training done (external run)"
elif [ -f "$GATE2_JSON" ]; then
    log "verifier v0 already trained ($GATE2_JSON exists)"
else
    log "training verifier v0 (4000 steps)..."
    $PY experiments/train_verifier_exp.py --steps 4000 > logs/orchestrate_train.log 2>&1 \
        || fail "verifier training failed (see logs/orchestrate_train.log)"
    tail -3 logs/orchestrate_train.log
    log "training done"
fi

# ---- 3. E2E grid run (N=10 + alpha_gate selection) -----------------------------
if [ -f outputs/experiments/e2e/e2e_results_grid.json ]; then
    log "E2E grid run already done"
else
    log "E2E grid run (N=10, tag=grid)..."
    $PY experiments/run_e2e.py --only-n 10 --tag grid > logs/orchestrate_e2e_grid.log 2>&1 \
        || fail "E2E grid run failed (see logs/orchestrate_e2e_grid.log)"
fi
ALPHA_GATE=$($PY -c "import json; print(json.load(open('outputs/experiments/e2e/e2e_results_grid.json'))['alpha_gate'])" 2>/dev/null || echo 0.5)
log "alpha_gate selected: $ALPHA_GATE"

# ---- 4+5. parallel: E2E n25/n50 (+ ablations unless skipped) -------------------
PIDS=()
for n in 25 50; do
    tag="n$n"
    if [ -f "outputs/experiments/e2e/e2e_results_${tag}.json" ]; then
        log "e2e ${tag} already done"
        continue
    fi
    log "launching e2e ${tag}"
    $PY experiments/run_e2e.py --only-n "$n" --tag "$tag" --alpha-gate "$ALPHA_GATE" --skip-alpha-grid \
        > "logs/orchestrate_e2e_${tag}.log" 2>&1 &
    PIDS+=($!)
done
if [ "${SKIP_ABLATIONS:-0}" != "1" ]; then
    for g in 0 1 2 3; do
        if ls outputs/experiments/ablations_real/ledger_group${g}.json > /dev/null 2>&1; then
            log "ablation group ${g} already done"
            continue
        fi
        log "launching ablation group ${g}"
        $PY experiments/run_ablations_real.py --group "$g" > "logs/orchestrate_abl_g${g}.log" 2>&1 &
        PIDS+=($!)
    done
else
    log "SKIP_ABLATIONS=1 — ablation groups launched separately"
fi

FAILED=0
for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    wait "$pid" || { log "process $pid failed"; FAILED=1; }
done
[ "$FAILED" -eq 0 ] || log "WARNING: some parallel processes failed (continuing with available artifacts)"

# ---- 6. merge E2E ----------------------------------------------------------------
log "merging E2E results"
$PY experiments/run_e2e.py --merge grid,n25,n50 > logs/orchestrate_e2e_merge.log 2>&1 \
    || log "WARNING: merge failed"

# ---- 7. mining + attribution ------------------------------------------------------
if [ ! -f outputs/experiments/attribution/attribution_results.json ]; then
    log "mining false accepts..."
    $PY experiments/run_attribution.py --mine --gate-on-mined > logs/orchestrate_mine.log 2>&1 \
        || log "WARNING: mining failed (continuing)"
    log "attribution analysis..."
    $PY experiments/run_attribution.py > logs/orchestrate_attr.log 2>&1 \
        || log "WARNING: attribution failed (continuing)"
else
    log "attribution already done"
fi

# ---- 8. report ------------------------------------------------------------------------
log "generating HTML report"
$PY experiments/make_report.py > logs/orchestrate_report.log 2>&1 \
    || fail "report generation failed (see logs/orchestrate_report.log)"
log "ALL DONE: outputs/experiments/report.html"