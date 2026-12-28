#!/usr/bin/env bash
# Resilient FireRedASR-AED-L download (WS-C B1.2) via hf-mirror.
# Pattern copied from scripts/wsb_download_resilient.sh: the observed
# 2026-12-27 failure mode (single connection caps ~2GB then stalls
# burst-then-freeze on unauthenticated transfers) applies to the 4.68GB
# model.pth.tar, so: per-file curl with -C - resume, in-flight speed-limit
# abort (exit 28 -> retry reconnects and resumes from current size), outer
# retry loop, size verification against the remote content-length.
# Files land in /data/apoman/models/FireRedASR-AED-L/ (same convention as
# the existing FireRedASR-LLM-L). Completion marker: ALL_DONE in the log.
set -u

MIRROR="https://hf-mirror.com"
REPO="FireRedTeam/FireRedASR-AED-L"
DEST="/data/apoman/models/FireRedASR-AED-L"
LOG_TAG="[aed-dl]"
mkdir -p "$DEST"

# file list (sizes verified 2026-12-28 against the HF API manifest):
#   model.pth.tar 4,678,597,714 B | dict.txt 71.4kB | train_bpe1000.model
#   252kB | cmvn.ark 1.31kB | cmvn.txt 2.99kB | config.yaml 0 B | README.md
FILES="model.pth.tar dict.txt train_bpe1000.model cmvn.ark cmvn.txt README.md"

remote_size() {
  curl -sIL --connect-timeout 30 --max-time 90 "$1" \
    | grep -i "^content-length" | tail -1 | tr -dc "0-9"
}

fetch() {
  local file="$1"
  local url="$MIRROR/$REPO/resolve/main/$file"
  local attempt=0
  # config.yaml is 0 bytes upstream -> create locally, no download.
  [ "$file" = "config.yaml" ] && { touch "$DEST/config.yaml"; return 0; }
  while [ $attempt -lt 40 ]; do
    attempt=$((attempt + 1))
    local local_sz remote_sz
    local_sz=$(stat -c%s "$DEST/$file" 2>/dev/null || echo 0)
    remote_sz=$(remote_size "$url")
    if [ -z "$remote_sz" ]; then
      echo "$LOG_TAG $file: no remote size (attempt $attempt) -- retry"
      sleep $((attempt * 5))
      continue
    fi
    if [ "$local_sz" = "$remote_sz" ] && [ "$local_sz" != "0" ]; then
      echo "$LOG_TAG $file complete ($local_sz B)"
      return 0
    fi
    echo "$LOG_TAG $file: resuming from $local_sz / $remote_sz (attempt $attempt)"
    # --speed-limit aborts a stalled transfer (exit 28); -C - resumes.
    curl -L -C - --connect-timeout 30 --max-time 3600 \
         --speed-limit 10240 --speed-time 120 \
         -o "$DEST/$file" "$url"
    local rc=$?
    if [ $rc -eq 0 ]; then
      local final_sz
      final_sz=$(stat -c%s "$DEST/$file" 2>/dev/null || echo 0)
      if [ "$final_sz" = "$remote_sz" ]; then
        echo "$LOG_TAG $file DONE ($final_sz B)"
        return 0
      fi
      echo "$LOG_TAG $file: size mismatch ($final_sz != $remote_sz) -- retry"
    else
      echo "$LOG_TAG $file: curl rc=$rc (stall/timeout) -- retry resume"
    fi
    sleep $((attempt * 3))
  done
  echo "$LOG_TAG $file: FAILED after 40 attempts"
  return 1
}

fail=0
for f in $FILES; do
  fetch "$f" || fail=1
done
touch "$DEST/config.yaml"
if [ $fail -eq 0 ]; then
  echo "ALL_DONE $(date -u +%FT%TZ)"
else
  echo "INCOMPLETE $(date -u +%FT%TZ)"
  exit 1
fi