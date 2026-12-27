#!/usr/bin/env bash
# WS-D D2 scaling-ladder driver (phase 1: ZH primary lineage, Track A).
#
# Pre-registered protocol (docs/WSB_SCALING_NOTES.md §3):
# - data-fixed: inserted_zh train/gate 3000/1800 items at ALL levels;
# - Track A: batch 8 x 4000 steps (production protocol) at S/M/L — identical
#   data/exposure/updates/schedule; only model size varies (VRAM-vs-
#   comparability tension reasoned in notes §3/§7.1);
# - predictor + masked predictor PINNED to 4 layers (D1.1 budget: L active
#   87.3M <= 100M);
# - seeds 20261221-22-23; init axis at S only: random vs 960h pretrain
#   (M/L size-matched pretrain out of scope — notes §3/§7.3);
# - sequential on GPU1; one log per run under logs/scale_*.log.
#
# Usage (server):  nohup bash experiments/wsd_ladder_grid.sh > logs/scale_grid_phase1.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv-gpu/bin/python
OUT=outputs/experiments
LOGS=logs
SEEDS=(20261221 20261222 20261223)

S_ARGS="--d-model 192 --n-layers 4 --n-heads 6 --pred-n-layers 4 --mask-pred-n-layers 4"
M_ARGS="--d-model 384 --n-layers 6 --n-heads 6 --pred-n-layers 4 --mask-pred-n-layers 4"
L_ARGS="--d-model 768 --n-layers 12 --n-heads 12 --pred-n-layers 4 --mask-pred-n-layers 4"
PRETRAIN=outputs/experiments/encoder_pretrain_960h/encoder_pretrain.pt

run() {
    local name=$1; shift
    echo "[grid] START ${name} $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=1 "$PY" "$@" > "${LOGS}/scale_${name}.log" 2>&1
    local rc=$?
    echo "[grid] EXIT rc=${rc} ${name} $(date '+%F %T')"
    return $rc
}

rc_total=0
# ---- ZH random-init Track A ladder: S x3, M x3, L x3 (9 runs) -------------
for s in "${SEEDS[@]}"; do
    run "zh_s_random_s${s}" experiments/train_verifier_zh.py \
        --seed "$s" --batch-size 8 --steps 4000 $S_ARGS \
        --output-dir "${OUT}/verifier_scale_s__random__s${s}" || rc_total=1
done
for s in "${SEEDS[@]}"; do
    run "zh_m_random_s${s}" experiments/train_verifier_zh.py \
        --seed "$s" --batch-size 8 --steps 4000 $M_ARGS \
        --output-dir "${OUT}/verifier_scale_m__random__s${s}" || rc_total=1
done
for s in "${SEEDS[@]}"; do
    run "zh_l_random_s${s}" experiments/train_verifier_zh.py \
        --seed "$s" --batch-size 8 --steps 4000 $L_ARGS \
        --output-dir "${OUT}/verifier_scale_l__random__s${s}" || rc_total=1
done
# ---- ZH init axis at S: 960h pretrained-encoder init x3 --------------------
for s in "${SEEDS[@]}"; do
    run "zh_s_pre960h_s${s}" experiments/train_verifier_zh.py \
        --seed "$s" --batch-size 8 --steps 4000 $S_ARGS --pretrained-encoder "${PRETRAIN}" \
        --output-dir "${OUT}/verifier_scale_s__pre960h__s${s}" || rc_total=1
done
echo "[grid] PHASE1 DONE rc=${rc_total} $(date '+%F %T')"
exit $rc_total