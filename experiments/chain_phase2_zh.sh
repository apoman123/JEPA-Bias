#!/bin/bash
# ============================================================================
# Phase-2 ZH chain -- WS-B FireRed glue decodes + AFG batch-8 re-eval +
# fragment/report rebuild. Canonical basis firered-zh-v1
# (docs/ZH_CANONICAL_BASIS.md; runbook = the "Phase-2 runbook" section there).
#
# HARD RULES baked in below:
#   * GPU1 ONLY (CUDA_VISIBLE_DEVICES=1 on every GPU stage; CPU stages get
#     CUDA_VISIBLE_DEVICES="" so they cannot touch GPU0 either).
#   * NEVER kills / signals / waits-on-any-specific-process: stage 0 only
#     POLLS the TCPGen chain log for its TCPGEN_ALL_DONE marker.
#   * GPU0 and the TCPGen chain processes are never touched.
#   * Fail-fast per stage, separate log files under logs/phase2_*.log.
#   * Idempotent: decode/result caches are reused; safe to re-run after any
#     failure. Success marker: logs/phase2_zh.done (ZH_PHASE2_DONE).
#
# Usage (server; after the parent pushes + the server pulls):
#   cd ~/JEPA-Bias
#   setsid nohup bash experiments/chain_phase2_zh.sh >> logs/phase2_chain.log 2>&1 &
#   tail -f logs/phase2_chain.log
# ============================================================================
set -euo pipefail

cd "$HOME/JEPA-Bias"
PY="$HOME/JEPA-Bias/.venv-gpu/bin/python"   # ALWAYS absolute (guardrail)
LOGS="$HOME/JEPA-Bias/logs"
MARKER="$LOGS/phase2_zh.done"
REPORT_OUT="$HOME/JEPA-Bias/outputs/experiments/final_v23/REPORT_V2_FINAL_interim.html"
mkdir -p "$LOGS"

log() { echo "[phase2 $(date '+%F %T')] $*"; }

# ---- idempotence: already done? --------------------------------------------
if [[ -f "$MARKER" ]] && grep -q "ZH_PHASE2_DONE" "$MARKER" 2>/dev/null; then
    log "ZH_PHASE2_DONE already present -- nothing to do (rm $MARKER to force)"
    exit 0
fi

# ---- stage 0: wait for the TCPGen chain (poll only; never disturb it) ------
log "stage 0: polling logs/tcpogen_chain.log for TCPGEN_ALL_DONE (60s cycle, 10h cap)"
deadline=$(( $(date +%s) + 10 * 3600 ))
while true; do
    if grep -q "TCPGEN_ALL_DONE" "$LOGS/tcpogen_chain.log" 2>/dev/null; then
        break
    fi
    if (( $(date +%s) > deadline )); then
        log "FAIL stage 0: TCPGEN_ALL_DONE not seen within 10h -- aborting (TCPGen chain untouched)"
        exit 1
    fi
    sleep 60
done
log "stage 0: TCPGen chain done marker seen; letting it settle 60s"
sleep 60
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv \
    >> "$LOGS/phase2_chain.log" 2>&1 || true

# ---- stage 1: AFG harness re-eval (rep3.0, batch-8 PINNED, per_item+meta) --
# Full SeACo (no --limit) so eval_results.json keeps complete provenance;
# the Dec-26 file is backed up once before the overwrite.
log "stage 1: afg re-eval (~15-25 min): rep3.0 batch8 full seaco + harness"
EV="$HOME/JEPA-Bias/outputs/experiments/afgbias_firered/eval_results.json"
if [[ -f "$EV" && ! -f "${EV%.json}_pre_batch8_backup.json" ]]; then
    cp "$EV" "${EV%.json}_pre_batch8_backup.json"
    log "stage 1: backed up eval_results.json -> *_pre_batch8_backup.json"
fi
CUDA_VISIBLE_DEVICES=1 JEPA_REP_PENALTY=3.0 "$PY" \
    experiments/run_afgbias_firered.py --stage eval --batch 8 \
    > "$LOGS/phase2_1_afg_reeval.log" 2>&1 \
    || { log "FAIL stage 1 (see logs/phase2_1_afg_reeval.log)"; exit 1; }
CUDA_VISIBLE_DEVICES=1 "$PY" experiments/run_afgbias_firered.py --stage analyze \
    >> "$LOGS/phase2_1_afg_reeval.log" 2>&1 \
    || { log "FAIL stage 1 analyze (see logs/phase2_1_afg_reeval.log)"; exit 1; }
log "stage 1: OK"

# ---- stage 2: WS-B glue decodes (5 arms x N{0,100} x 3 seeds, batch 8) -----
# ~21k utts; smoke first (non-empty-decode gates, 6448f7a discipline).
log "stage 2: WS-B glue runner --stage all (~30-45 min)"
CUDA_VISIBLE_DEVICES=1 JEPA_REP_PENALTY=3.0 "$PY" \
    experiments/run_wsb_zh_firered.py --stage all --batch 8 \
    > "$LOGS/phase2_2_wsb.log" 2>&1 \
    || { log "FAIL stage 2 (see logs/phase2_2_wsb.log)"; exit 1; }
log "stage 2: OK"

# ---- stage 3: always_boost true-alpha sweep {0.4, 2, 4} --------------------
# alpha=1.0 (primary) is a cache hit from stage 2; ~12.6k new utts.
log "stage 3: alpha sweep (~15-25 min)"
CUDA_VISIBLE_DEVICES=1 JEPA_REP_PENALTY=3.0 "$PY" \
    experiments/run_wsb_zh_firered.py --stage eval --arms always_boost \
    --alphas 0.4,2,4 --batch 8 \
    > "$LOGS/phase2_3_alpha_sweep.log" 2>&1 \
    || { log "FAIL stage 3 (see logs/phase2_3_alpha_sweep.log)"; exit 1; }
CUDA_VISIBLE_DEVICES=1 "$PY" experiments/run_wsb_zh_firered.py --stage analyze \
    >> "$LOGS/phase2_3_alpha_sweep.log" 2>&1 \
    || { log "FAIL stage 3 analyze (see logs/phase2_3_alpha_sweep.log)"; exit 1; }
log "stage 3: OK"

# ---- stage 4: fragment rebuild (CPU) ----------------------------------------
log "stage 4: unify_zh_numbers fragment rebuild (CPU)"
CUDA_VISIBLE_DEVICES= "$PY" scripts/unify_zh_numbers.py --basis firered \
    > "$LOGS/phase2_4_unify.log" 2>&1 \
    || { log "FAIL stage 4 (see logs/phase2_4_unify.log) -- cross-checks refuse to emit on artifact drift"; exit 1; }
log "stage 4: OK"

# ---- stage 5: headline artifact + report rebuild (CPU) ----------------------
log "stage 5: final_v23_fill_headline + ws6 report rebuild (CPU)"
CUDA_VISIBLE_DEVICES= "$PY" scripts/final_v23_fill_headline.py \
    --artifacts-dir outputs/experiments \
    > "$LOGS/phase2_5_report.log" 2>&1 \
    || { log "FAIL stage 5 fill (see logs/phase2_5_report.log)"; exit 1; }
CUDA_VISIBLE_DEVICES= "$PY" scripts/ws6_build_final_report.py \
    --artifacts-dir outputs/experiments --out "$REPORT_OUT" \
    >> "$LOGS/phase2_5_report.log" 2>&1 \
    || { log "FAIL stage 5 ws6 (see logs/phase2_5_report.log)"; exit 1; }
log "stage 5: OK -> $REPORT_OUT"

# ---- marker ------------------------------------------------------------------
GIT_HEAD=$(git -C "$HOME/JEPA-Bias" rev-parse --short HEAD 2>/dev/null || echo unknown)
echo "ZH_PHASE2_DONE $(date -u +%FT%TZ) git=$GIT_HEAD" > "$MARKER"
log "ALL STAGES DONE -> $MARKER"