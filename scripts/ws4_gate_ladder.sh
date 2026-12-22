#!/usr/bin/env bash
# WS4 scaling ladder: Mode A disc-head gate training at each encoder-pretrain
# data scale (9.75h -> 116h -> 960h), SAME gate protocol at every point.
#
# Gate protocol (config-matched to the 0.744 present-vs-rest disc-head
# reference run verifier_p1_improved): train_verifier_exp.py --disc-head
# --include-negatives --steps 4000 (lam_m 0.5 default, lam_disc 1.0), the
# ONLY variable being the --pretrained-encoder checkpoint (scale-specific).
# Seeds {20261221, 20261222, 20261223} match the v1.5 learning-curve seed
# set (proposal §6.7). Runs are serial (each ~5 min on GPU1) and skip
# scales/seeds whose gate2_results.json already exists (resumable).
#
# Server-only (paths assume ~/PreVer-Bias + .venv-gpu). Usage:
#   bash scripts/ws4_gate_ladder.sh 9h 116h        # small/medium first
#   bash scripts/ws4_gate_ladder.sh 960h           # after pretraining done
set -u
cd "$(dirname "$0")/.."
SEEDS=(20261221 20261222 20261223)
mkdir -p logs
for scale in "$@"; do
    case "$scale" in
        9h)   CK=outputs/experiments/encoder_pretrain/encoder_pretrain.pt ;;
        116h) CK=outputs/experiments/encoder_pretrain_116h/encoder_pretrain.pt ;;
        960h) CK=outputs/experiments/encoder_pretrain_960h/encoder_pretrain.pt ;;
        *)    echo "[ws4] unknown scale '$scale' (want 9h|116h|960h)"; exit 1 ;;
    esac
    if [ ! -f "$CK" ]; then
        echo "[ws4] ERROR: encoder checkpoint missing: $CK"; exit 1
    fi
    for seed in "${SEEDS[@]}"; do
        out="outputs/experiments/ws4_gate_${scale}_s${seed}"
        if [ -f "$out/gate2_results.json" ]; then
            echo "[ws4] skip ${scale} s${seed} (exists)"
            continue
        fi
        echo "[ws4] $(date +%H:%M:%S) gate train scale=${scale} seed=${seed} ckpt=${CK}"
        CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
            .venv-gpu/bin/python experiments/train_verifier_exp.py \
            --pretrained-encoder "$CK" --output-dir "$out" \
            --disc-head --include-negatives --steps 4000 --seed "$seed" \
            > "logs/ws4_gate_${scale}_s${seed}.log" 2>&1
        rc=$?
        echo "[ws4] $(date +%H:%M:%S) ${scale} s${seed} exit=${rc}"
        if [ "$rc" -ne 0 ]; then
            echo "[ws4] ERROR: run failed; tail of logs/ws4_gate_${scale}_s${seed}.log:"
            tail -5 "logs/ws4_gate_${scale}_s${seed}.log"
            exit "$rc"
        fi
    done
done
echo "[ws4] ladder done: $*"