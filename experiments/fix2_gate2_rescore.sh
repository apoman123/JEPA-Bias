#!/usr/bin/env bash
# Wave-2 gate2 re-score: --skip-train re-eval with fixed per-item window
# truncation (F1) for every checkpoint with a pre-fix gate2_results.json.
set -u
cd ~/JEPA-Bias
PY=.venv-gpu/bin/python
mkdir -p logs
: > logs/fix2_gate2_rescore.log
while read -r d; do
  [ -f "$d/checkpoint.pt" ] || { echo "SKIP no checkpoint: $d" >> logs/fix2_gate2_rescore.log; continue; }
  [ -f "$d/gate2_results.json" ] || continue
  seed=$($PY -c "import json;print(json.load(open('$d/gate2_results.json'))['meta']['seed'])")
  size_args=$($PY -c "
import json; s=json.load(open('$d/gate2_results.json'))['meta'].get('size') or {}
print('--d-model', s.get('d_model',192), '--n-layers', s.get('n_layers',4), '--n-heads', s.get('n_heads',6),
      '--pred-n-layers', s.get('pred_n_layers',4), '--mask-pred-n-layers', s.get('mask_pred_n_layers',4),
      '--patch-frames', s.get('patch_frames',3))")
  case "$d" in
    *verifier_p1_improved*|*verifier_scale_en_*)
      script=experiments/train_verifier_exp.py; extra="--disc-head --include-negatives" ;;
    *) script=experiments/train_verifier_zh.py; extra="" ;;
  esac
  echo "[fix2-gate2] START $d seed=$seed $(date '+%F %T')" >> logs/fix2_gate2_rescore.log
  CUDA_VISIBLE_DEVICES=1 $PY $script --skip-train --seed "$seed" $size_args $extra \
      --output-dir "$d" > "logs/fix2_gate2_$(basename $d).log" 2>&1
  echo "[fix2-gate2] EXIT rc=$? $d $(date '+%F %T')" >> logs/fix2_gate2_rescore.log
done < <(ls -d outputs/experiments/verifier_p1_improved outputs/experiments/verifier_zh_p1 outputs/experiments/verifier_scale_*/ 2>/dev/null | sort)
echo "[fix2-gate2] ALL DONE $(date '+%F %T')" >> logs/fix2_gate2_rescore.log
