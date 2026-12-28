#!/usr/bin/env bash
# WS-D overnight follow-up driver (parent directive 2026-12-28: GPU1 free,
# window unbound — the earlier 45-min harness cost gate and the "~4h-each
# M/L pretrain out-of-scope" scoping are OVERRIDDEN; original gates kept as
# historical record in docs/WSB_SCALING_NOTES.md §7/§9).
#
# Serial stages on GPU1 (fail-fast per stage; independent stages continue):
#   1. harness L-cell (wsdL1): score -> calscore -> b0 -> calibrate -> gate-eval
#   2. M size-matched 960h pretrain (VRAM-probe batch selection, compute-matched
#      steps: FLOPs vs S = 28k x b1024; masked predictor pinned to 4 layers)
#   3. M init-axis verifier runs x3 seeds (Track A protocol)
#   4. L size-matched 960h pretrain (same budget rule; fallback M-only if
#      infeasible/unstable)
#   5. L init-axis verifier runs x3 seeds
#
# Usage (server):  nohup bash experiments/wsd_overnight.sh > logs/scale_overnight.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv-gpu/bin/python
OUT=outputs/experiments
LOGS=logs
SEEDS=(20261221 20261222 20261223)

S_ARGS="--d-model 192 --n-layers 4 --n-heads 6 --pred-n-layers 4 --mask-pred-n-layers 4"
M_ARGS="--d-model 384 --n-layers 6 --n-heads 6 --pred-n-layers 4 --mask-pred-n-layers 4"
L_ARGS="--d-model 768 --n-layers 12 --n-heads 12 --pred-n-layers 4 --mask-pred-n-layers 4"
CKPT_L="$OUT/verifier_scale_l__random__s20261221"

echo "[overnight] BEGIN $(date '+%F %T')  host free mem:"; free -g | head -2

# ---------------- Stage 1: harness L-cell (wsdL1) ---------------------------
echo "[overnight] STAGE1 harness-L-cell start $(date '+%T')"
for st in score calscore b0 calibrate gate-eval; do
    extra=""
    case "$st" in
        score|calscore) extra="--checkpoint-dir $CKPT_L --seeds 20261221 --n-sweep 0,100" ;;
    esac
    CUDA_VISIBLE_DEVICES=1 "$PY" experiments/run_v2_zh.py --stage "$st" --tag wsdL1 $extra \
        > "$LOGS/scale_harness_l_${st}.log" 2>&1
    rc=$?
    echo "[overnight] STAGE1 $st rc=$rc $(date '+%T')"
    if [ $rc -ne 0 ] && [ "$st" != "b0" ]; then break; fi
done

# ---------------- Stage 2/4: size-matched pretrains -------------------------
# Compute-matched budget (pre-registered, notes §9): total FLOPs == S 960h
# pretrain (28k steps x batch 1024). Trainable-param ratios vs S (3.192M):
# M = (7.276+7.448)/3.192 = 4.61 (masked pred pinned 4); L = (57.069+29.348)/
# 3.192 = 27.07. steps = 28000*1024 / (batch * ratio). Batch = largest that
# survives a 20-step VRAM probe (candidates descending; standing VRAM directive).
pretrain_size() {  # $1=M|L  $2=d_model $3=n_layers $4=n_heads  $5=ratio_x100  $6..=batch candidates
    local tag=$1 d=$2 nl=$3 nh=$4 ratio=$5; shift 5
    local out="$OUT/encoder_pretrain_960h_$(echo $tag | tr A-Z a-z)"
    local chosen="" steps=0
    for B in "$@"; do
        echo "[overnight] STAGE-pretrain-$tag probe batch=$B $(date '+%T')"
        CUDA_VISIBLE_DEVICES=1 "$PY" experiments/pretrain_encoder.py \
            --steps 20 --batch-size "$B" --max-chunks 4096 \
            --d-model "$d" --n-layers "$nl" --n-heads "$nh" --pred-n-layers 4 \
            --segments-dir segments_960h --output-dir "wsd_probe_pt_${tag,,}_b${B}" \
            --log-every 10 --checkpoint-every 100000 \
            > "$LOGS/scale_pretrain_${tag,,}_probe_b${B}.log" 2>&1
        if [ $? -eq 0 ]; then chosen=$B; break; fi
        echo "[overnight] STAGE-pretrain-$tag probe batch=$B FAILED (OOM?) — halving"
    done
    if [ -z "$chosen" ]; then
        echo "[overnight] STAGE-pretrain-$tag NO FEASIBLE BATCH — boundary documented, skipping"
        return 1
    fi
    steps=$(( 28000 * 1024 * 100 / (chosen * ratio) ))   # ratio passed x100
    echo "[overnight] STAGE-pretrain-$tag chosen batch=$chosen steps=$steps $(date '+%T')"
    CUDA_VISIBLE_DEVICES=1 "$PY" experiments/pretrain_encoder.py \
        --steps "$steps" --batch-size "$chosen" \
        --d-model "$d" --n-layers "$nl" --n-heads "$nh" --pred-n-layers 4 \
        --segments-dir segments_960h --output-dir "encoder_pretrain_960h_$(echo $tag | tr A-Z a-z)" \
        --checkpoint-every 500 --log-every 100 \
        > "$LOGS/scale_pretrain_${tag,,}.log" 2>&1
    local rc=$?
    echo "[overnight] STAGE-pretrain-$tag main rc=$rc steps=$steps batch=$chosen $(date '+%T')"
    # stability check: last history entry l_pred finite + anchor entropy fraction
    if [ $rc -eq 0 ]; then
        "$PY" experiments/wsd_stability_check.py "$out/history.json" \
            || echo "[overnight] STAGE-pretrain stability WARN"
    fi
    return $rc
}

echo "[overnight] STAGE2 M pretrain start $(date '+%T')"
pretrain_size M 384 6 6 461 2048 1024 512 || echo "[overnight] STAGE2 M PRETRAIN FAILED"

# ---------------- Stage 3: M init-axis x3 -----------------------------------
if [ -f "$OUT/encoder_pretrain_960h_m/encoder_pretrain.pt" ]; then
    for s in "${SEEDS[@]}"; do
        echo "[overnight] STAGE3 m-init s=$s $(date '+%T')"
        CUDA_VISIBLE_DEVICES=1 "$PY" experiments/train_verifier_zh.py \
            --seed "$s" --batch-size 8 --steps 4000 $M_ARGS \
            --pretrained-encoder "$OUT/encoder_pretrain_960h_m/encoder_pretrain.pt" \
            --output-dir "$OUT/verifier_scale_m__pre960h__s${s}" \
            > "$LOGS/scale_zh_m_pre960h_s${s}.log" 2>&1
        echo "[overnight] STAGE3 m-init s=$s rc=$? $(date '+%T')"
    done
else
    echo "[overnight] STAGE3 skipped (no M pretrain ckpt)"
fi

echo "[overnight] STAGE4 L pretrain start $(date '+%T')"
pretrain_size L 768 12 12 2707 512 256 128 || echo "[overnight] STAGE4 L PRETRAIN FAILED (fallback: M-only, boundary documented)"

# ---------------- Stage 5: L init-axis x3 -----------------------------------
if [ -f "$OUT/encoder_pretrain_960h_l/encoder_pretrain.pt" ]; then
    for s in "${SEEDS[@]}"; do
        echo "[overnight] STAGE5 l-init s=$s $(date '+%T')"
        CUDA_VISIBLE_DEVICES=1 "$PY" experiments/train_verifier_zh.py \
            --seed "$s" --batch-size 8 --steps 4000 $L_ARGS \
            --pretrained-encoder "$OUT/encoder_pretrain_960h_l/encoder_pretrain.pt" \
            --output-dir "$OUT/verifier_scale_l__pre960h__s${s}" \
            > "$LOGS/scale_zh_l_pre960h_s${s}.log" 2>&1
        echo "[overnight] STAGE5 l-init s=$s rc=$? $(date '+%T')"
    done
else
    echo "[overnight] STAGE5 skipped (no L pretrain ckpt)"
fi

echo "[overnight] ALL DONE $(date '+%F %T')"