#!/usr/bin/env bash
# WS2 chain: S2.1 Tier-1 rerun arms + S2.5 N=2000 sweep + S2.3/S2.5 tables.
#
# GPU1-exclusive (GPU0 is reserved for the Qwen4 serve). Phases run
# SEQUENTIALLY -- one heavy job at a time -- except the established
# per-seed worker parallelism inside the score/e2e/s21 phases (seed-scoped
# cache files, wave-2 pattern). Every stage is cache-backed and idempotent:
# re-running the chain after a crash resumes where it stopped.
#
# Phase map:
#   A  rare_extra CAR templates (CPU-only; N=2000 CAR fairness)
#   B  LM word-score cache from train-clean-100 transcripts (CPU)
#   C  LM-boost beta grid selection (GPU)
#   D  CTC spotter sanity + hybrid calibration (GPU; fails loudly if the
#      spotter signal is degenerate)
#   E  S2.1 arms (lm_shallow_fusion, ctc_ws_gate) N<=1000, 3 seed workers
#   F  v2 calibration scoring at N=2000 (GPU, single worker)
#   G  v2 e2e score caches at N=2000, 3 seed workers
#   H  b0 first-pass hypotheses for the N=2000 subsets
#   I  v2 e2e decode at N=2000, 3 seed workers
#   J  WS2 arms at N=2000, 3 seed workers
#   K  v2 gate metrics + merged analysis over the full sweep (CPU)
#   L  WS2 tables S2.1/S2.3/S2.5 (md+csv) + significance (CPU)
#
# Launch: setsid nohup bash experiments/v2_ws2_chain.sh >/dev/null 2>&1 </dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
TAG=v2
SEEDS=(20261221 20261222 20261223)
mkdir -p logs

# single-instance lock (stale locks are removed on exit)
LOCK=logs/.v2_ws2_chain.lock
if ! (set -o noclobber; echo $$ > "$LOCK") 2>/dev/null; then
    echo "[ws2 $(date +%H:%M:%S)] another chain instance holds $LOCK; exiting"
    exit 1
fi
trap 'rm -f "$LOCK"' EXIT

exec >> logs/v2_ws2_chain.log 2>&1
ts() { date +%H:%M:%S; }
gpu() { nvidia-smi -i 1 --query-gpu=utilization.gpu,memory.used \
        --format=csv,noheader 2>/dev/null || echo "n/a"; }

run() {  # run <logfile> <cmd...>
    local logf="$1"; shift
    echo "[ws2 $(ts)] === $* -> $logf (gpu1: $(gpu)) ==="
    "$@" >> "$logf" 2>&1
    local rc=$?
    echo "[ws2 $(ts)] === exit=$rc : $* ==="
    return $rc
}

workers() {  # workers <tag> <logfile-prefix> <cmd...>  (per-seed parallel)
    # Both CLIs parse interleaved options, so appending `--seeds <s>` is
    # safe even after an nargs="+" --n-sweep list.
    local tag="$1" pre="$2"; shift 2
    local pids=() rc=0
    for s in "${SEEDS[@]}"; do
        ( "$@" --seeds "$s" >> "${pre}_${s}.log" 2>&1
          echo "[ws2 $(ts)] ${tag} seed=$s exit=$?" ) &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    return $rc
}

echo "[ws2 $(ts)] CHAIN START (pid $$, gpu1: $(gpu))"

# --- A: rare_extra CAR templates (N=2000 fairness; CPU-only) --------------
run logs/ws2_ext_templates.log \
    $PY experiments/ws2_build_ext_templates.py --workers 12 || exit 1

# --- B: LM word scores (CPU) ----------------------------------------------
run logs/ws2_lm.log \
    $PY experiments/run_ws2_sota.py --stage lm --tag "$TAG" || exit 1

# --- C: beta selection (GPU) ------------------------------------------------
run logs/ws2_beta.log \
    $PY experiments/run_ws2_sota.py --stage beta --tag "$TAG" || exit 1

# --- D: CTC sanity + hybrid calibration (GPU) --------------------------------
run logs/ws2_ctccal.log \
    $PY experiments/run_ws2_sota.py --stage ctccal --tag "$TAG" || exit 1

# --- E: S2.1 arms, N<=1000, per-seed workers ----------------------------------
echo "[ws2 $(ts)] === phase E: s21 N<=1000 (3 seed workers; gpu1: $(gpu)) ==="
workers s21 logs/ws2_s21 \
    $PY experiments/run_ws2_sota.py --stage s21 --tag "$TAG" \
    --n-sweep 0 100 500 1000 || { echo "[ws2] s21 worker failure"; exit 1; }

# --- F: v2 calibration scoring at N=2000 (GPU, single worker) ----------------
run logs/v2w3_calscore2000.log \
    $PY experiments/run_v2_core.py --stage calscore --tag "$TAG" --ns 2000 \
    || exit 1

# --- G: v2 e2e score caches at N=2000 (GPU, per-seed workers) -----------------
echo "[ws2 $(ts)] === phase G: score N=2000 (3 seed workers; gpu1: $(gpu)) ==="
workers score2000 logs/v2w3_score2000 \
    $PY experiments/run_v2_core.py --stage score --tag "$TAG" \
    --n-sweep 2000 || { echo "[ws2] score2000 worker failure"; exit 1; }

# --- H: b0 first-pass hypotheses for the N=2000 subsets -----------------------
run logs/v2w3_b0_2000.log \
    $PY experiments/run_v2_core.py --stage b0 --tag "$TAG" --n-sweep 2000 \
    || exit 1

# --- I: v2 e2e decode at N=2000 (GPU, per-seed workers) -----------------------
echo "[ws2 $(ts)] === phase I: e2e N=2000 (3 seed workers; gpu1: $(gpu)) ==="
workers e2e2000 logs/v2w3_e2e2000 \
    $PY experiments/run_v2_core.py --stage e2e --tag "$TAG" \
    --n-sweep 2000 || { echo "[ws2] e2e2000 worker failure"; exit 1; }

# --- J: WS2 arms at N=2000 (GPU, per-seed workers) ----------------------------
echo "[ws2 $(ts)] === phase J: s21 N=2000 (3 seed workers; gpu1: $(gpu)) ==="
workers s21-2000 logs/ws2_s21_2000 \
    $PY experiments/run_ws2_sota.py --stage s21 --tag "$TAG" \
    --n-sweep 2000 || { echo "[ws2] s21-2000 worker failure"; exit 1; }

# --- K: v2 gate metrics + merged analysis over the full sweep (CPU) -----------
run logs/v2w3_gate_eval.log \
    $PY experiments/run_v2_core.py --stage gate-eval --tag "$TAG" \
    --n-sweep 0,100,500,1000,2000 || exit 1
run logs/v2w3_analyze.log \
    $PY experiments/run_v2_core.py --stage analyze --tag "$TAG" \
    --seeds 20261221,20261222,20261223 --n-sweep 0,100,500,1000,2000 || exit 1

# --- L: WS2 tables (S2.1/S2.3/S2.5 md+csv + significance) (CPU) ---------------
run logs/ws2_analyze.log \
    $PY experiments/run_ws2_sota.py --stage analyze --tag "$TAG" \
    --seeds 20261221 20261222 20261223 --n-sweep 0 100 500 1000 2000 || exit 1

echo "[ws2 $(ts)] WS2 CHAIN DONE"