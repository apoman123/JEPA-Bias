#!/usr/bin/env bash
# WS-D D2 scaling-ladder driver (phase 2: EN replication + Track B + resolution).
#
# Pre-registered (docs/WSB_SCALING_NOTES.md §3/§6): launched AFTER phase-1
# results are in; EN production recipe = disc-head + include-negatives
# (lam_disc 1.0 auto), residual mean (EXP_CONFIG default), batch 8 x 4000.
# Track B = VRAM-efficiency regime at the 32k sample budget (L: batch 512 x
# 62 steps ~77GB; M: batch 1024 x 31 steps ~53GB). Resolution axis D2.5 =
# patch_frames 3->1 at S and L (1 seed, ZH).
#
# Usage (server):  nohup bash experiments/wsd_ladder_grid_phase2.sh > logs/scale_grid_phase2.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv-gpu/bin/python
OUT=outputs/experiments
LOGS=logs
SEEDS=(20261221 20261222 20261223)

S_ARGS="--d-model 192 --n-layers 4 --n-heads 6 --pred-n-layers 4 --mask-pred-n-layers 4"
M_ARGS="--d-model 384 --n-layers 6 --n-heads 6 --pred-n-layers 4 --mask-pred-n-layers 4"
L_ARGS="--d-model 768 --n-layers 12 --n-heads 12 --pred-n-layers 4 --mask-pred-n-layers 4"
EN_RECIPE="--disc-head --include-negatives"

run() {
    local name=$1; shift
    echo "[grid] START ${name} $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=1 "$PY" "$@" > "${LOGS}/scale_${name}.log" 2>&1
    local rc=$?
    echo "[grid] EXIT rc=${rc} ${name} $(date '+%F %T')"
    return $rc
}

rc_total=0
# ---- EN replication: S x3 + L x3 random (Track A) --------------------------
for s in "${SEEDS[@]}"; do
    run "en_s_random_s${s}" experiments/train_verifier_exp.py \
        --seed "$s" --batch-size 8 --steps 4000 $S_ARGS $EN_RECIPE \
        --output-dir "${OUT}/verifier_scale_en_s__random__s${s}" || rc_total=1
done
for s in "${SEEDS[@]}"; do
    run "en_l_random_s${s}" experiments/train_verifier_exp.py \
        --seed "$s" --batch-size 8 --steps 4000 $L_ARGS $EN_RECIPE \
        --output-dir "${OUT}/verifier_scale_en_l__random__s${s}" || rc_total=1
done
# ---- Track B: VRAM-efficiency regime (32k sample budget, 1 seed) -----------
run "zh_l_trackb_b512x62_s20261221" experiments/train_verifier_zh.py \
    --seed 20261221 --batch-size 512 --steps 62 $L_ARGS \
    --output-dir "${OUT}/verifier_scale_zh_l__random_b512x62__s20261221" || rc_total=1
run "zh_m_trackb_b1024x31_s20261221" experiments/train_verifier_zh.py \
    --seed 20261221 --batch-size 1024 --steps 31 $M_ARGS \
    --output-dir "${OUT}/verifier_scale_zh_m__random_b1024x31__s20261221" || rc_total=1
# ---- D2.5 resolution axis: patch_frames 3->1 at S and L (ZH, 1 seed) -------
run "zh_s_patch1_s20261221" experiments/train_verifier_zh.py \
    --seed 20261221 --batch-size 8 --steps 4000 $S_ARGS --patch-frames 1 \
    --output-dir "${OUT}/verifier_scale_zh_s__patch1__s20261221" || rc_total=1
run "zh_l_patch1_s20261221" experiments/train_verifier_zh.py \
    --seed 20261221 --batch-size 8 --steps 4000 $L_ARGS --patch-frames 1 \
    --output-dir "${OUT}/verifier_scale_zh_l__patch1__s20261221" || rc_total=1
echo "[grid] PHASE2 DONE rc=${rc_total} $(date '+%F %T')"
exit $rc_total