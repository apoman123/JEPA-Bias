#!/usr/bin/env bash
# Wave-2 continuation watcher v2 (server-side automation, race-safe).
#
# Sequence:
#   1. Wait for the wave-1 chain to finish (logs/v2_wave1.log: "WAVE1 DONE").
#      If the wave-1 chain dies without DONE, abort -- do NOT run wave-2 on
#      top of a broken wave-1 (its caches/thresholds are wave-2 prereqs).
#   2. Wait for the wave-2a calibration caches (N=500/1000; "WAVE2A DONE" in
#      logs/v2_wave2a.log). If its process dies without DONE, relaunch ONCE
#      (idempotent caches).
#   3. Wait for ANY in-flight `v2_wave2_score.sh` batch to finish (an earlier
#      automation may have launched the per-seed score workers ahead of this
#      watcher; two concurrent batches would race on the same seed-scoped
#      cache files). Generous timeout; abort with a logged blocker on timeout.
#   4. Run `v2_wave2_score.sh` once as an idempotent top-up: completes any
#      missing caches (crashed/partial first batch) or is a fast no-op when
#      all 12 large-N score caches exist.
#   5. Verify the 12 large-N score caches exist, then run the wave-2 main
#      chain (`v2_wave2.sh`: score no-op -> b0 -> per-seed e2e workers ->
#      gate-eval -> analyze, full N sweep 0/100/500/1000 merged).
#
# Launch: setsid nohup bash experiments/v2_wave2_cont.sh >/dev/null 2>&1 </dev/null &
# (the script appends its own log to logs/v2_wave2_cont.log)
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

mkdir -p logs
exec >> logs/v2_wave2_cont.log 2>&1
ts() { date +%H:%M:%S; }

echo "[v2w2c $(ts)] watcher v2 started (pid $$)"

# --- 1. wave-1 completion (critical path for the core question) -----------
echo "[v2w2c $(ts)] step 1: waiting for WAVE1 DONE ..."
W1_OK=0
for _ in $(seq 1 900); do  # up to 15 h
    if grep -q "WAVE1 DONE" logs/v2_wave1.log 2>/dev/null; then W1_OK=1; break; fi
    if ! pgrep -f "bash experiments/v2_wave1.sh" > /dev/null 2>&1; then
        echo "[v2w2c $(ts)] BLOCKER: wave-1 chain exited without 'WAVE1 DONE' -- aborting wave-2 continuation"
        exit 1
    fi
    sleep 60
done
if [ "$W1_OK" -ne 1 ]; then
    echo "[v2w2c $(ts)] BLOCKER: timeout (15h) waiting for wave-1 -- aborting"
    exit 1
fi
echo "[v2w2c $(ts)] wave-1 DONE -- verified"

# --- 2. wave-2a calibration caches (N=500/1000) ----------------------------
echo "[v2w2c $(ts)] step 2: waiting for WAVE2A DONE ..."
W2A_OK=0
RELAUNCHED=0
for _ in $(seq 1 600); do  # up to 10 h
    if grep -q "WAVE2A DONE" logs/v2_wave2a.log 2>/dev/null; then W2A_OK=1; break; fi
    if pgrep -f "run_v2_core.py --stage calscore --tag v2 --ns 500,1000" > /dev/null 2>&1; then
        sleep 60
        continue
    fi
    if [ "$RELAUNCHED" -eq 0 ]; then
        echo "[v2w2c $(ts)] wave-2a process gone without DONE -- relaunching once (idempotent)"
        setsid nohup bash experiments/v2_wave2a.sh >> logs/v2_wave2a.log 2>&1 < /dev/null &
        RELAUNCHED=1
        sleep 120
        continue
    fi
    echo "[v2w2c $(ts)] BLOCKER: wave-2a died again after relaunch -- aborting"
    exit 1
done
if [ "$W2A_OK" -ne 1 ]; then
    echo "[v2w2c $(ts)] BLOCKER: wave-2a did not finish within 10h (relaunched=$RELAUNCHED) -- aborting"
    exit 1
fi
echo "[v2w2c $(ts)] wave-2a DONE -- calibration caches ready"

# --- 3. wait for any in-flight score batch (race avoidance) ----------------
echo "[v2w2c $(ts)] step 3: waiting for any in-flight v2_wave2_score.sh batch ..."
for _ in $(seq 1 360); do  # up to 6 h
    if ! pgrep -f "bash experiments/v2_wave2_score.sh" > /dev/null 2>&1; then
        echo "[v2w2c $(ts)] no score batch in flight"
        break
    fi
    sleep 60
done
if pgrep -f "bash experiments/v2_wave2_score.sh" > /dev/null 2>&1; then
    echo "[v2w2c $(ts)] BLOCKER: a score batch is still in flight after 6h -- aborting (manual check needed)"
    exit 1
fi

# --- 4. idempotent score top-up ---------------------------------------------
echo "[v2w2c $(ts)] step 4: running v2_wave2_score.sh (idempotent top-up) ..."
bash experiments/v2_wave2_score.sh
RC=$?
echo "[v2w2c $(ts)] v2_wave2_score.sh exit=$RC"
if [ "$RC" -ne 0 ]; then
    echo "[v2w2c $(ts)] BLOCKER: wave-2 score top-up failed (rc=$RC) -- not starting wave-2 main"
    exit 1
fi

# --- 5. verify large-N caches, then wave-2 main chain -----------------------
N_CACHE=$(ls outputs/experiments/v2_core/cache/e2e_scores_s*_n500__v2_*.json \
              outputs/experiments/v2_core/cache/e2e_scores_s*_n1000__v2_*.json 2>/dev/null | wc -l)
echo "[v2w2c $(ts)] step 5: large-N score caches present: $N_CACHE/12"
if [ "$N_CACHE" -ne 12 ]; then
    echo "[v2w2c $(ts)] BLOCKER: expected 12 large-N score caches, found $N_CACHE -- aborting"
    exit 1
fi
echo "[v2w2c $(ts)] running v2_wave2.sh (score no-op -> b0 -> e2e x3 -> gate-eval -> analyze) ..."
bash experiments/v2_wave2.sh
RC=$?
echo "[v2w2c $(ts)] v2_wave2.sh exit=$RC"
if [ "$RC" -ne 0 ]; then
    echo "[v2w2c $(ts)] BLOCKER: wave-2 main chain failed (rc=$RC)"
    exit 1
fi
echo "[v2w2c $(ts)] WAVE2 CONTINUATION COMPLETE"
exit 0