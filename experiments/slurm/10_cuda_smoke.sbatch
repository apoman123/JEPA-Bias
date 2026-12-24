#!/usr/bin/env bash
#SBATCH --job-name=jepa-cuda-smoke
#SBATCH --account=MST114506
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --output=/work/apoman123/logs/cuda_smoke_%j.log
#SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=<your-email>   # optional: uncomment to get mail
#
# Verify torch.cuda on a COMPUTE node (the login node has NO GPU).
# This is the equivalent of queued job 1116071 — check that job's output
# FIRST (`sacct -j 1116071` / the mail); re-run this only if 1116071 is
# gone or failed.
#
# Submit: sbatch --account=MST114506 experiments/slurm/10_cuda_smoke.sbatch
set -euo pipefail
cd /work/apoman123/JEPA-Bias

.venv-gpu/bin/python - <<'EOF'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("mem_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    x = torch.randn(512, 512, device="cuda")
    print("matmul_ok:", bool((x @ x).sum().isfinite()))
else:
    raise SystemExit("CUDA NOT available on compute node — investigate before experiments")
print("CUDA SMOKE OK")
EOF