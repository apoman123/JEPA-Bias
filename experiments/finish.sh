#!/usr/bin/env bash
# finish.sh — post-training chain: wait for fresh v0 -> E2E grid -> n25/n50
# -> merge -> mining -> attribution -> HTML report.
#
# Waits via marker-file mtime: gate2_results.json must be newer than
# logs/.train_start_marker AND no train process may be running, so a stale
# (previous run's) artifact can never trigger an early proceed.

set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
PY=.venv-gpu/bin/python
mkdir -p logs

log() { echo "[finish $(date +%H:%M:%S)] $*"; }
fail() { log "FATAL: $*"; exit 1; }

MARKER=logs/.train_start_marker
G2=outputs/experiments/verifier_v0/gate2_results.json

log "waiting for fresh v0 training (gate2 newer than marker)..."
for i in $(seq 1 240); do
    if [ -f "$G2" ] && [ "$G2" -nt "$MARKER" ] && ! pgrep -f "[t]rain_verifier_exp" > /dev/null 2>&1; then
        break
    fi
    sleep 30
done
{ [ -f "$G2" ] && [ "$G2" -nt "$MARKER" ]; } || fail "fresh gate2_results.json not found (training crashed? check logs/orchestrate_train.log)"
log "v0 training complete"

# ---- E2E grid (N=10 + alpha_gate selection) ---------------------------------
if [ -f outputs/experiments/e2e/e2e_results_grid.json ]; then
    log "grid already done"
else
    log "E2E grid run..."
    $PY experiments/run_e2e.py --only-n 10 --tag grid > logs/finish_e2e_grid.log 2>&1 \
        || fail "grid failed (logs/finish_e2e_grid.log)"
fi
ALPHA_GATE=$($PY -c "import json; print(json.load(open('outputs/experiments/e2e/e2e_results_grid.json'))['alpha_gate'])" 2>/dev/null || echo 2.0)
log "alpha_gate=$ALPHA_GATE"

# ---- n25/n50 in parallel (optional) -------------------------------------------
# Skipped by default: E2E hotword recall is ~0 at this reduced scale (the
# TTS-overlay insertion is masked by the natural speech, so Whisper never
# transcribes the hotword regardless of biasing). N-scaling would only add
# RTF/FA data points on a degenerate recall curve. Set RUN_NSCALING=1 to
# include the N=25/50 blocks.
if [ "${RUN_NSCALING:-0}" = "1" ]; then
PIDS=()
for n in 25 50; do
    tag="n$n"
    if [ -f "outputs/experiments/e2e/e2e_results_${tag}.json" ]; then
        log "$tag already done"
        continue
    fi
    log "launching e2e $tag"
    $PY experiments/run_e2e.py --only-n "$n" --tag "$tag" --alpha-gate "$ALPHA_GATE" --skip-alpha-grid \
        > "logs/finish_e2e_${tag}.log" 2>&1 &
    PIDS+=($!)
done
for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    wait "$pid" || log "e2e process $pid failed (continuing)"
done
else
    log "RUN_NSCALING off — skipping n25/n50 (E2E recall degenerate at this scale)"
fi

# ---- wait for ablation ledgers (<= 4 h) ----------------------------------------
log "waiting for ablation ledgers..."
for i in $(seq 1 480); do
    n=$(ls outputs/experiments/ablations_real/ledger_group*.json 2>/dev/null | wc -l)
    [ "$n" -ge 4 ] && break
    if ! pgrep -f "[r]un_ablations_real" > /dev/null 2>&1; then
        log "ablation processes gone (ledgers: $n/4) — proceeding with what exists"
        break
    fi
    sleep 30
done
log "ledgers present: $(ls outputs/experiments/ablations_real/ledger_group*.json 2>/dev/null | wc -l)/4"

# ---- merge + mine + attribution + report ----------------------------------------
log "merging E2E"
$PY experiments/run_e2e.py --merge grid,n25,n50 > logs/finish_merge.log 2>&1 || log "merge failed"
log "mining + gate-on-mined"
$PY experiments/run_attribution.py --mine --gate-on-mined > logs/finish_mine.log 2>&1 || log "mining failed"
log "attribution"
$PY experiments/run_attribution.py > logs/finish_attr.log 2>&1 || log "attribution failed"
log "report"
$PY experiments/make_report.py > logs/finish_report.log 2>&1 || fail "report failed (logs/finish_report.log)"
log "ALL DONE: outputs/experiments/report.html"