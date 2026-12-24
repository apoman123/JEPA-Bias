#!/usr/bin/env bash
# =============================================================================
# nano4 LOGIN-NODE setup — JEPA-Bias v2.3 pivot (CPU/network only; NO GPU,
# NO Slurm). Run after `ssh apoman123@nano4.nchc.org.tw` (password + OTP):
#
#   cd /work/apoman123/JEPA-Bias && bash experiments/slurm/00_setup_login_node.sh
#
# Idempotent: every step skips when its target already exists.
# Written overnight 2026-12-24 (local-only cron) — NOT yet executed on nano4.
# =============================================================================
set -euo pipefail

REPO=/work/apoman123/JEPA-Bias
WORK=/work/apoman123
MODELS=$WORK/models
PY=$REPO/.venv-gpu/bin/python
mkdir -p "$MODELS" "$WORK/logs" "$REPO/logs"

log() { echo "[setup $(date '+%F %T')] $*"; }

cd "$REPO"

# --- 1) FireRedASR source repo (zh runner backbone code via PYTHONPATH) -----
if [ ! -d "$WORK/FireRedASR" ]; then
  log "cloning FireRedASR ..."
  git clone https://github.com/FireRedTeam/FireRedASR.git "$WORK/FireRedASR"
else
  log "FireRedASR repo present"
fi

# --- 2) SeACo-Paraformer repo (ws3_zh_hotwords.py copies its dev/test lists
#        into data/vocabs/seaco_aishell1/) ------------------------------------
mkdir -p "$REPO/data/raw/seaco_paraformer"
if [ ! -d "$REPO/data/raw/seaco_paraformer/SeACo-Paraformer" ]; then
  log "cloning SeACo-Paraformer ..."
  git clone https://github.com/R1ckShi/SeACo-Paraformer.git \
    "$REPO/data/raw/seaco_paraformer/SeACo-Paraformer"
else
  log "SeACo-Paraformer present"
fi

# --- 3) Models (HF downloads; login node has no GPU — download only) --------
HF="$REPO/.venv-gpu/bin/hf"
[ -x "$HF" ] || HF="$REPO/.venv-gpu/bin/huggingface-cli"

hf_dl() {  # hf_dl <repo_id> <local_dir>
  log "hf download $1 -> $2"
  "$HF" download "$1" --local-dir "$2"
}

[ -d "$MODELS/whisper-large-v3" ] || \
  hf_dl openai/whisper-large-v3 "$MODELS/whisper-large-v3"
[ -d "$MODELS/FireRedASR-LLM-L" ] || \
  hf_dl FireRedTeam/FireRedASR-LLM-L "$MODELS/FireRedASR-LLM-L"
# LLM-L depends on Qwen2-7B-Instruct INSIDE the model dir — the runner reads
# MODEL_DIR/Qwen2-7B-Instruct directly (run_afgbias_firered.py):
if [ ! -d "$MODELS/FireRedASR-LLM-L/Qwen2-7B-Instruct" ]; then
  hf_dl Qwen/Qwen2-7B-Instruct \
    "$MODELS/FireRedASR-LLM-L/Qwen2-7B-Instruct"
fi
# STRETCH (plan R4 — minimum viable versatility = FireRedASR + Whisper;
# uncomment only if time/queue allows):
#   hf_dl FireRedTeam/FireRedASR-AED-L        "$MODELS/FireRedASR-AED-L"
#   hf_dl ASLP-lab/OSUM                       "$MODELS/OSUM"
#   hf_dl moonshotai/Kimi-Audio-7B-Instruct   "$MODELS/Kimi-Audio-7B-Instruct"

# run_afgbias_en.py default model path is <repo>/models/whisper-large-v3:
mkdir -p "$REPO/models"
[ -e "$REPO/models/whisper-large-v3" ] || \
  ln -s "$MODELS/whisper-large-v3" "$REPO/models/whisper-large-v3"

# --- 4) Piper TTS voices (ONNX + config; the TTS backend does NOT
#        auto-download — PiperTTSBackend reads <voice>.onnx(.json) from
#        experiments/data/piper_models/). URL pattern verified 2026-12-24
#        (rhasspy/piper-voices, v1.0.0 layout). ------------------------------
PIPER_DIR=$REPO/experiments/data/piper_models
mkdir -p "$PIPER_DIR"
piper_voice() {  # piper_voice <hf_path> <file_base>
  local base="$2" ext dest
  for ext in onnx onnx.json; do
    dest="$PIPER_DIR/${base}.${ext}"
    [ -f "$dest" ] && continue
    log "piper voice: ${base}.${ext}"
    curl -sSL --retry 3 -o "$dest" \
      "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/$1/${base}.${ext}"
  done
}
piper_voice en/en_US/lessac/high   en_US-lessac-high    # EN train (4 voices)
piper_voice en/en_US/ryan/medium   en_US-ryan-medium
piper_voice en/en_US/amy/medium    en_US-amy-medium
piper_voice en/en_US/danny/low     en_US-danny-low
piper_voice en/en_US/joe/medium    en_US-joe-medium     # EN hold-out voice
piper_voice zh/zh_CN/huayan/medium zh_CN-huayan-medium # zh anchor voice

log "setup complete. Next: 10_cuda_smoke / 01_data_download / 02_data_build"