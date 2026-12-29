#!/usr/bin/env bash
# Wave-2 gate2 re-score round 2: 2 concurrent workers, CPU-affinity pinned.
# Skips any dir whose gate2_results.json differs from the pre-fix backup.
set -u
cd ~/JEPA-Bias
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
PY=.venv-gpu/bin/python
one() {
  d=$1; cpus=$2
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
  echo "[fix2-gate2-r2] START $d cpus=$cpus $(date '+%F %T')" >> logs/fix2_gate2_r2.log
  CUDA_VISIBLE_DEVICES=1 taskset -c "$cpus" $PY $script --skip-train --seed "$seed" $size_args $extra \
      --output-dir "$d" > "logs/fix2_gate2_$(basename $d).log" 2>&1
  echo "[fix2-gate2-r2] EXIT rc=$? $d $(date '+%F %T')" >> logs/fix2_gate2_r2.log
}
# build remaining list by md5 vs backup
$PY - <<'PYEOF' > /tmp/fix2_remaining.txt
import hashlib, glob, os
for d in sorted(glob.glob("outputs/experiments/verifier_p1_improved")+glob.glob("outputs/experiments/verifier_zh_p1")+glob.glob("outputs/experiments/verifier_scale_*")):
    b=f"logs/fix2_backup_gate2/{os.path.basename(d.rstrip('/'))}.gate2_results.json"
    if not os.path.exists(d+"/gate2_results.json") or not os.path.exists(b): continue
    if hashlib.md5(open(d+"/gate2_results.json","rb").read()).hexdigest()==hashlib.md5(open(b,"rb").read()).hexdigest():
        print(d)
PYEOF
i=0
while read -r d; do
  [ $((i % 2)) -eq 0 ] && cpus="0-15" || cpus="16-31"
  one "$d" "$cpus" &
  while [ "$(jobs -r | wc -l)" -ge 2 ]; do wait -n; done
  i=$((i+1))
done < /tmp/fix2_remaining.txt
wait
echo "[fix2-gate2-r2] ALL DONE $(date '+%F %T')" >> logs/fix2_gate2_r2.log
