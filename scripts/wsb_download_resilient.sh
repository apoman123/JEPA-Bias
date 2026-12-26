#!/usr/bin/env bash
# Resilient WS-B backbone download (OSUM + Kimi-Audio-7B) via hf-mirror.
#
# Observed 2026-12-27: both HF-direct and hf-mirror cap a single
# connection at ~2GB then stall (burst-then-freeze on unauthenticated
# transfers). Countermeasure: per-file curl with -C - resume, an
# in-flight speed-limit abort (exit 28 -> the retry reconnects and
# resumes from the current file size), and an outer retry loop. Files
# land in ~/models_hf/<org>--<repo>/ for directory-style loading
# (OSUM ships a single infer.pt; its repo code defines the model).
# Completion marker: the final ALL_DONE line in the log.
set -u

MIRROR="https://hf-mirror.com"
BASE="$HOME/models_hf"

remote_size() { # remote_size <url> -> content-length digits or empty
  curl -sIL --connect-timeout 30 --max-time 60 "$1" \
    | grep -i "^content-length" | tail -1 | tr -dc "0-9"
}

fetch() { # fetch <repo> <subdir-or-empty> <filename>
  local repo="$1" sub="$2" file="$3"
  # Local layout: repo id with "/" -> "--" (matches the dir names the
  # runners load from: ~/models_hf/<org>--<repo>/). URLs keep the slash.
  local dir="$BASE/${repo//\//--}"
  [ -n "$sub" ] && dir="$BASE/${repo//\//--}/$sub"
  local url="$MIRROR/$repo/resolve/main"
  [ -n "$sub" ] && url="$url/$sub"
  url="$url/$file"
  mkdir -p "$dir"
  local local_sz remote_sz attempt=0
  local_sz=$(stat -c%s "$dir/$file" 2>/dev/null || echo 0)
  remote_sz=$(remote_size "$url")
  if [ -z "$remote_sz" ]; then
    echo "[dl] $repo/$sub$file SKIP (no remote size / 404?)"
    return 0
  fi
  if [ "$local_sz" = "$remote_sz" ] && [ "$local_sz" != "0" ]; then
    echo "[dl] $repo/$sub$file already complete ($local_sz)"
    return 0
  fi
  echo "[dl] $repo/$sub$file start (local=$local_sz remote=$remote_sz)"
  while true; do
    curl -sSL -C - --connect-timeout 30 --speed-limit 4096 --speed-time 25 \
         -o "$dir/$file" "$url"
    local rc=$?
    if [ "$rc" -eq 0 ]; then
      echo "[dl] $repo/$sub$file done ($(stat -c%s "$dir/$file" 2>/dev/null) bytes)"
      return 0
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -gt 500 ]; then
      echo "[dl] $repo/$sub$file FAILED after $attempt attempts (rc=$rc)"
      return 1
    fi
    echo "[dl] $repo/$sub$file retry $attempt rc=$rc size=$(stat -c%s "$dir/$file" 2>/dev/null || echo 0)"
    sleep 3
  done
}

OSUM="ASLP-lab/OSUM"
KIMI="moonshotai/Kimi-Audio-7B"

# --- OSUM (single-file checkpoint; repo code defines the model) ---
fetch "$OSUM" "" "infer.pt"
fetch "$OSUM" "" "README.md"

# --- Kimi-Audio-7B: config/code/tokenizer first ---
for f in config.json generation_config.json configuration_moonshot_kimia.py \
         modeling_moonshot_kimia.py special_tokens_map.json tiktoken.model \
         tokenization_kimia.py tokenizer_config.json \
         model.safetensors.index.json; do
  fetch "$KIMI" "" "$f"
done
fetch "$KIMI" "audio_detokenizer" "config.yaml"
fetch "$KIMI" "audio_detokenizer" "model.pt"
fetch "$KIMI" "vocoder" "config.json"
fetch "$KIMI" "vocoder" "model.pt"

# --- Kimi model shards ---
for i in $(seq 1 35); do
  fetch "$KIMI" "" "model-$i-of-35.safetensors"
done
fetch "$KIMI" "" "model-36-of-36.safetensors"

# --- bundled whisper-large-v3 encoder files ---
for f in README.md added_tokens.json config.json generation_config.json \
         merges.txt model.safetensors normalizer.json \
         preprocessor_config.json special_tokens_map.json tokenizer.json \
         tokenizer_config.json vocab.json; do
  fetch "$KIMI" "whisper-large-v3" "$f"
done

# --- Kimi-Audio-7B-Instruct (parent-approved switch 2026-12-27: BASE-7B
# cannot transcribe — boundary documented in docs/WSB_KIMI_NOTES.md;
# Instruct is the official transcription release). Same layout as BASE,
# fetched into its own double-dash dir; completed BASE files above are
# size-guard skipped on relaunch. ---
KIMI_I="moonshotai/Kimi-Audio-7B-Instruct"
for f in config.json generation_config.json configuration_moonshot_kimia.py \
         modeling_moonshot_kimia.py special_tokens_map.json tiktoken.model \
         tokenization_kimia.py tokenizer_config.json \
         model.safetensors.index.json; do
  fetch "$KIMI_I" "" "$f"
done
fetch "$KIMI_I" "audio_detokenizer" "config.yaml"
fetch "$KIMI_I" "audio_detokenizer" "model.pt"
fetch "$KIMI_I" "vocoder" "config.json"
fetch "$KIMI_I" "vocoder" "model.pt"
for i in $(seq 1 35); do
  fetch "$KIMI_I" "" "model-$i-of-35.safetensors"
done
fetch "$KIMI_I" "" "model-36-of-36.safetensors"
for f in README.md added_tokens.json config.json generation_config.json \
         merges.txt model.safetensors normalizer.json \
         preprocessor_config.json special_tokens_map.json tokenizer.json \
         tokenizer_config.json vocab.json; do
  fetch "$KIMI_I" "whisper-large-v3" "$f"
done

echo "[dl] ALL_DONE"