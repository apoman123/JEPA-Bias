#!/usr/bin/env bash
# =============================================================================
# WS3 S3.2 — AISHELL-1 (OpenSLR-33) resumable parallel downloader.
#
# Why not the HF mirror: AISHELL/AISHELL-1 on HuggingFace carries only 100 of
# the 400 speaker tarballs (S0002-S0101, 3.71 GB). The official OpenSLR-33
# archive (data_aishell.tgz, 15,582,913,665 bytes) is the complete corpus, so
# we download from openslr.org with parallel ranged streams (single-stream
# throughput measured ~0.8 MB/s; 4 streams ~2.7 MB/s aggregate).
#
# Usage:  bash scripts/ws3_aishell_download.sh [dest_dir] [n_chunks]
# Resume: rerun after any interruption; complete chunks are skipped, partial
#         chunks are resumed via HTTP range. Final archive is gzip-tested and
#         extracted next to the chunks; chunks are removed only after a
#         successful `tar -tzf` listing check.
# =============================================================================
set -u

DEST="${1:-$HOME/PreVer-Bias/data/raw/aishell1}"
N_CHUNKS="${2:-8}"
BASE="https://www.openslr.org/resources/33"
ARCHIVE="data_aishell.tgz"
EXPECTED_SIZE=15582913665   # Content-Length from openslr.org, verified 2026-12-22
RES_URL="$BASE/resource_aishell.tgz"

mkdir -p "$DEST/chunks" "$DEST/logs"
cd "$DEST"

log() { echo "[$(date '+%F %T')] $*"; }

# ---- resource archive (tiny: transcripts + metadata, ~1.2 MB) --------------
if [ ! -s resource_aishell.tgz ]; then
    log "downloading resource_aishell.tgz"
    curl -sS --fail -o resource_aishell.tgz "$RES_URL" || { log "FAIL resource_aishell.tgz"; exit 1; }
fi

# ---- main archive: parallel ranged chunks ----------------------------------
CHUNK_SIZE=$(( (EXPECTED_SIZE + N_CHUNKS - 1) / N_CHUNKS ))
pids=()
for i in $(seq 0 $((N_CHUNKS - 1))); do
    start=$((i * CHUNK_SIZE))
    end=$((start + CHUNK_SIZE - 1))
    [ $end -ge $EXPECTED_SIZE ] && end=$((EXPECTED_SIZE - 1))
    want=$((end - start + 1))
    part="chunks/${ARCHIVE}.part$(printf '%02d' "$i")"
    if [ -f "$part" ] && [ "$(stat -c%s "$part")" -eq "$want" ]; then
        log "chunk $i already complete ($want bytes), skip"
        continue
    fi
    (
        # Resume-safe: each attempt appends only the missing byte range
        # (range start = chunk start + bytes already on disk). A failed
        # attempt leaves its appended prefix, so the next attempt continues
        # exactly where it stopped. Loop guards against flaky disconnects.
        for attempt in 1 2 3 4 5 6 7 8 9 10; do
            got=$(stat -c%s "$part" 2>/dev/null || echo 0)
            if [ "$got" -ge "$want" ]; then break; fi
            # NOTE: no curl --retry here — an internal retry would re-append
            # the same range and duplicate bytes; the outer loop recomputes
            # the missing range from the on-disk size, which is self-healing.
            curl -sS --fail -r "$((start + got))-$end" "$BASE/$ARCHIVE" >> "$part"
            rc=$?
            [ $rc -eq 0 ] && break
            log "chunk $i attempt $attempt failed (rc=$rc), retrying in 15s"
            sleep 15
        done
        got=$(stat -c%s "$part" 2>/dev/null || echo 0)
        if [ "$got" -ne "$want" ]; then
            log "chunk $i INCOMPLETE ($got/$want) — rerun this script to resume"
            exit 1
        fi
        log "chunk $i complete ($want bytes)"
    ) &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
if [ "$fail" -ne 0 ]; then
    log "FAIL: some chunks incomplete; rerun to resume"
    exit 1
fi

# ---- assemble + verify -----------------------------------------------------
log "assembling $ARCHIVE from $N_CHUNKS chunks"
cat chunks/${ARCHIVE}.part* > "$ARCHIVE.tmp"
actual=$(stat -c%s "$ARCHIVE.tmp")
if [ "$actual" -ne "$EXPECTED_SIZE" ]; then
    log "FAIL: assembled size $actual != expected $EXPECTED_SIZE"
    mv "$ARCHIVE.tmp" "$ARCHIVE.bad"
    exit 1
fi
mv "$ARCHIVE.tmp" "$ARCHIVE"
log "gzip integrity test"
gzip -t "$ARCHIVE" || { log "FAIL: gzip -t"; exit 1; }
log "tar listing check (no full extract yet)"
tar -tzf "$ARCHIVE" > tar_listing.txt || { log "FAIL: tar -tzf"; exit 1; }
n_wav=$(grep -c '\.wav$' tar_listing.txt)
log "archive OK: $n_wav wav entries listed"

# ---- extract (idempotent) ---------------------------------------------------
if [ ! -d data_aishell ]; then
    log "extracting to $DEST (this takes a while)"
    tar -xzf "$ARCHIVE" -C "$DEST" || { log "FAIL: extract"; exit 1; }
fi
tar -xzf resource_aishell.tgz -C "$DEST" || true

# ---- nested per-speaker tarballs --------------------------------------------
# The official data_aishell.tgz ships data_aishell/wav/Sxxxx.tar.gz (one tarball
# per speaker, each containing "<split>/Sxxxx/BAC009SxxxxWxxxx.wav"); the HF
# mirror re-hosts these same tarballs. Expand them next to the tarballs.
shopt -s nullglob
nested=(data_aishell/wav/S*.tar.gz)
if [ ${#nested[@]} -gt 0 ]; then
    log "expanding ${#nested[@]} nested speaker tarballs"
    for f in "${nested[@]}"; do
        tar -xzf "$f" -C data_aishell/wav/ || { log "FAIL: nested extract $f"; exit 1; }
    done
    n_wavs=$(find data_aishell/wav -iname '*.wav' | wc -l)
    if [ "$n_wavs" -lt 141000 ]; then
        log "FAIL: only $n_wavs wavs after nested extraction (expected ~141,925)"
        exit 1
    fi
    log "nested extraction OK: $n_wavs wavs; removing speaker tarballs"
    rm -f data_aishell/wav/S*.tar.gz
fi

n_disk=$(find data_aishell/wav -iname '*.wav' 2>/dev/null | wc -l)
log "extracted: $n_disk wav files on disk"
log "DONE"