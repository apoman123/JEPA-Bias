#!/usr/bin/env bash
# Wave-2 gate2 re-score, parallel: 5 concurrent workers over dirs not yet
# rc=0 in logs/fix2_gate2_rescore.log (plus the in-flight one excluded by
# marker file). Thread-capped per process; batch 64 (batch-independent post-F1).
set -u
cd ~/JEPA-Bias
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
PY=.venv-gpu/bin/python
done_dirs=$(grep "EXIT rc=0" logs/fix2_gate2_rescore.log 2>/dev/null | awk "{print $4}" | sort -u)
running=$(grep "START" logs/fix2_gate2_rescore.log 2>/dev/null | tail -1 | awk '{print $4}')
echo "parallel gate2: done=$(echo "$done_dirs" | wc -l) running=$running" >> logs/fix2_gate2_parallel.log
one() {
  d=$1
  [ -f "$d/checkpoint.pt" ] && [ -f "$d/gate2_results.json" ] || return 0
  seed=$($PY -c "import json;print(json.load(open('$d/gate2_results.json'))['meta']['seed'])")
  size_args=$($PY -c "
import json; s=json.load(open('$d/gate2_results.json'))['meta'].get('size') or {}
print('--d-model', s.get('d_model',192), '--n-layers', s.get('n_layers',4), '--n-heads', s.get('n_heads',6),
      '--pred-n-layers', s.get('pred_n_layers',4), '--mask-pred-n-layers', s.get('mask_pred_n_layers',4),
      '--patch-frames', s.get('patch_frames',3))")
  case "$d" in
    *verifier_p1_improved*|*verifier_scale_en_*) script=experiments/train_verifier_exp.py; extra="--disc-head --include-negatives" ;;
    *) script=experiments/train_verifier_zh.py; extra="" ;;
  esac
  echo "[fix2-gate2-par] START $d $(date '+%F %T')" >> logs/fix2_gate2_parallel.log
  CUDA_VISIBLE_DEVICES=1 $PY $script --skip-train --seed "$seed" $size_args $extra \
      --output-dir "$d" > "logs/fix2_gate2_$(basename $d).log" 2>&1
  echo "[fix2-gate2-par] EXIT rc=$? $d $(date '+%F %T')" >> logs/fix2_gate2_parallel.log
}
export -f one 2>/dev/null || true
for d in $(ls -d outputs/experiments/verifier_p1_improved outputs/experiments/verifier_zh_p1 outputs/experiments/verifier_scale_*/ 2>/dev/null | sort); do
  case " $done_dirs " in *" $d "*) continue;; esac
  [ "$d" = "$running" ] && continue
  one "$d" &
  while [ "$(jobs -r | wc -l)" -ge 5 ]; do wait -n; done
done
wait
echo "[fix2-gate2-par] ALL DONE $(date '+%F %T')" >> logs/fix2_gate2_parallel.log
