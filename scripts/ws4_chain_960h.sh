#!/usr/bin/env bash
# WS4 chain (server): wait for the 960h encoder pretraining to exit, verify
# it completed (history.json + checkpoint), then run the 960h gate ladder and
# the WS4 scaling analysis (CSVs + curves). Mirrors the _chain_116h.sh
# convention so the long-lead-time pipeline survives SSH disconnects.
#
# Usage (server):
#   setsid nohup bash scripts/ws4_chain_960h.sh > logs/ws4_chain_960h.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
echo "[chain] $(date +%H:%M:%S) waiting for 960h pretrain (pgrep pretrain_encoder.py segments_960h) ..."
while pgrep -f "pretrain_encoder.py.*segments_960h" >/dev/null 2>&1; do
    sleep 60
done
echo "[chain] $(date +%H:%M:%S) pretrain exited; log tail:"
tail -5 logs/pretrain_960h_v2.log
CK=outputs/experiments/encoder_pretrain_960h/encoder_pretrain.pt
if [ ! -f outputs/experiments/encoder_pretrain_960h/history.json ] || [ ! -f "$CK" ]; then
    echo "[chain] ERROR: 960h pretraining did not complete (history.json/checkpoint missing)"
    exit 1
fi
echo "[chain] $(date +%H:%M:%S) launching 960h gate ladder (3 seeds)"
bash scripts/ws4_gate_ladder.sh 960h
echo "[chain] $(date +%H:%M:%S) running WS4 scaling analysis (all scales)"
.venv-gpu/bin/python experiments/ws4_scaling_analysis.py 2>&1 | tail -25
echo "[chain] $(date +%H:%M:%S) done"