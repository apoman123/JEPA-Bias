"""Dataset manifest, vocab builders, synthetic assets, HF conversion.

Network-free core (fully unit-testable): manifest loading/stats, transcript
vocab builders (Rare5k / entity candidates / ZH hotword candidates), seeded
synthetic noise/RIR generators, homophone + anti-context self-built set
builders, lhotse-cut parsing, and unified arrow-schema conversion helpers.
Thin network adapters live in ``scripts/download_datasets.py``.

Unified schema (one record per utterance; ``Dataset.load_from_disk``-able):

    audio_id       str    deterministic, source-scoped
    audio_bytes    bytes  16-bit PCM WAV (mono; decode with soundfile)
    sampling_rate  int    audio sample rate in Hz
    text           str    reference transcript, verbatim (Simplified zh as-is)
    split          str    train/dev/test per source convention
    speaker        str    "" when unknown
    duration_s     float
    extra          str    JSON blob (source metadata: chapter, cut id, ...)

Audio is stored as plain binary WAV + metadata rather than the ``datasets``
Audio feature: that feature's encoder requires torchcodec (heavy,
FFmpeg-backed), while plain arrow columns keep ``load_from_disk`` working on
any machine with zero extra runtime dependencies.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import yaml

UNIFIED_FIELDS = ("audio_id", "audio_bytes", "sampling_rate", "text", "split", "speaker", "duration_s", "extra")
STATUSES = ("downloadable", "selfbuilt", "pending_release")
SPECIAL_BASELINE_TOKENS = ("cbias-unified-eval",)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def load_manifest(path: str | Path) -> dict:
    """Load the dataset manifest YAML.

    Args:
        path: Manifest file (``configs/datasets.yaml``).

    Returns:
        Dict with ``defaults`` and ``datasets`` keys.

    Raises:
        ValueError: On a manifest without datasets or duplicate ids.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    entries = raw.get("datasets") or []
    if not entries:
        raise ValueError(f"{path}: manifest has no datasets")
    ids = [str(e["id"]) for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate dataset ids: {ids}")
    return {"defaults": dict(raw.get("defaults") or {}), "datasets": entries}


def manifest_stats(manifest: dict) -> dict:
    """Aggregate download statistics over the manifest.

    Args:
        manifest: ``load_manifest`` output.

    Returns:
        Stats dict: counts by status/lang/source, verified-size sum and ids,
        approx-size ids, and the set of covered baseline tokens.
    """
    entries = manifest["datasets"]
    by_status: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    by_source: dict[str, int] = {}
    verified_sum = 0.0
    verified_ids: list[str] = []
    approx_ids: list[str] = []
    baselines: set[str] = set()
    for e in entries:
        status = str(e.get("status", "downloadable"))
        by_status[status] = by_status.get(status, 0) + 1
        lang = str(e.get("lang", "?"))
        by_lang[lang] = by_lang.get(lang, 0) + 1
        source = str(e.get("source", "none"))
        by_source[source] = by_source.get(source, 0) + 1
        size = e.get("size_gb_verified")
        if isinstance(size, (int, float)):
            verified_sum += float(size)
            verified_ids.append(str(e["id"]))
        elif e.get("size_note"):
            approx_ids.append(str(e["id"]))
        baselines.update(str(b) for b in (e.get("baselines_using") or []))
    return {
        "n_datasets": len(entries),
        "by_status": by_status,
        "by_lang": by_lang,
        "by_source": by_source,
        "size_gb_verified_sum": round(verified_sum, 2),
        "size_gb_verified_ids": sorted(verified_ids),
        "size_gb_approx_ids": sorted(approx_ids),
        "baselines_covered": sorted(baselines),
    }


# ---------------------------------------------------------------------------
# Vocab builders (benchmark-aligned lists; deterministic)
# ---------------------------------------------------------------------------

def tokenize_en(text: str) -> list[str]:
    """Lowercase alphabetic tokenization for English transcripts.

    Args:
        text: Raw transcript line.

    Returns:
        Tokens matching ``[a-z']+``.
    """
    return re.findall(r"[a-z']+", text.lower())


def rare_words_from_transcripts(
    texts: Sequence[str], n_common: int = 5000, n_rare: int = 5000
) -> dict:
    """Build the Rare5k-style bias list (cbias/Pundak-2018 lineage).

    Frequency-ranked vocabulary: ``common`` = top ``n_common`` words,
    ``rare`` = the next ``n_rare`` words. Ties break alphabetically so the
    list is deterministic given identical transcripts.

    Args:
        texts: Transcript lines (English).
        n_common: Size of the common block (default 5000, cbias protocol).
        n_rare: Size of the rare/bias block.

    Returns:
        Dict with ``common``, ``rare``, ``n_tokens``, ``n_types``.
    """
    freq: dict[str, int] = {}
    n_tokens = 0
    for line in texts:
        toks = tokenize_en(line)
        n_tokens += len(toks)
        for t in toks:
            freq[t] = freq.get(t, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    words = [w for w, _c in ranked]
    return {
        "common": words[:n_common],
        "rare": words[n_common : n_common + n_rare],
        "n_tokens": n_tokens,
        "n_types": len(freq),
    }


def entity_like_words(texts: Sequence[str], n: int = 500) -> list[str]:
    """Extract proper-noun-like candidates from English transcripts.

    Heuristic: tokens containing an uppercase letter at a non-initial token
    position (sentence-initial capitalization is excluded), ranked by
    frequency, ties alphabetical. Deterministic.

    Args:
        texts: Transcript lines (English, earnings-call style).
        n: Maximum number of candidates to return.

    Returns:
        Ranked candidate word list.
    """
    freq: dict[str, int] = {}
    for line in texts:
        tokens = line.split()
        for pos, tok in enumerate(tokens):
            if pos == 0:
                continue
            cleaned = tok.strip(".,;:!?\"'()[]{}-").lower()
            core = re.sub(r"[^A-Za-z']", "", tok)
            if core and any(c.isupper() for c in core) and cleaned:
                freq[cleaned] = freq.get(cleaned, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _c in ranked][:n]


def zh_hotword_candidates(
    texts: Sequence[str],
    n: int = 1000,
    min_len: int = 2,
    max_len: int = 4,
    min_freq: int = 3,
) -> list[str]:
    """Generate Simplified-Chinese hotword candidates from transcripts.

    M0 candidate generator: character n-grams (length ``min_len``..``max_len``)
    over punctuation-stripped transcripts, ranked by frequency (ties: longer
    first, then lexicographic), filtered by ``min_freq``. Real word
    segmentation lands in M1; this is deterministic and testable now.

    Args:
        texts: Transcript lines (Simplified Chinese kept verbatim).
        n: Maximum candidates.
        min_len: Shortest n-gram.
        max_len: Longest n-gram.
        min_freq: Minimum occurrence count.

    Returns:
        Ranked candidate list.
    """
    freq: dict[str, int] = {}
    for line in texts:
        cleaned = re.sub(r"[\s\W_]+", "", line, flags=re.UNICODE)
        # keep CJK characters only for n-gram counting
        cleaned = "".join(ch for ch in cleaned if "\u4e00" <= ch <= "\u9fff")
        for length in range(min_len, max_len + 1):
            for i in range(len(cleaned) - length + 1):
                gram = cleaned[i : i + length]
                freq[gram] = freq.get(gram, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [g for g, c in ranked if c >= min_freq][:n]


# ---------------------------------------------------------------------------
# Synthetic robustness assets (S2; deterministic, seeded)
# ---------------------------------------------------------------------------

def synthesize_noise(
    seconds: float, sr: int = 16000, kind: str = "white", seed: int = 0
) -> np.ndarray:
    """Generate a deterministic noise clip.

    Args:
        seconds: Clip duration.
        sr: Sample rate.
        kind: ``white`` / ``pink`` (FFT 1/f shaping) / ``brown`` (integrated
            white, detrended).
        seed: RNG seed.

    Returns:
        float32 array in [-0.95, 0.95].

    Raises:
        ValueError: On unknown kind or non-positive duration.
    """
    if seconds <= 0:
        raise ValueError("synthesize_noise: seconds must be positive")
    if kind not in ("white", "pink", "brown"):
        raise ValueError(f"synthesize_noise: unknown kind {kind!r}")
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    if kind == "white":
        arr = rng.standard_normal(n)
    elif kind == "pink":
        arr = rng.standard_normal(n)
        spec = np.fft.rfft(arr)
        freqs = np.fft.rfftfreq(n)
        freqs[freqs == 0] = 1.0
        spec /= np.sqrt(freqs)
        arr = np.fft.irfft(spec, n=n)
    else:  # brown
        arr = np.cumsum(rng.standard_normal(n))
        arr -= np.linspace(arr[0], arr[-1], n)  # detrend
    peak = float(np.max(np.abs(arr))) or 1.0
    return (arr / peak * 0.95).astype(np.float32)


def synthesize_rir(
    seconds: float = 1.0, sr: int = 16000, decay: float = 8.0, seed: int = 0
) -> np.ndarray:
    """Generate a deterministic synthetic room impulse response.

    Exponentially decaying noise; peak-normalized to 1.0. Stands in for a
    measured RIR dataset (no download, no licensing) for the S2 stress test.

    Args:
        seconds: IR length.
        sr: Sample rate.
        decay: Exponential decay constant (larger = shorter tail).
        seed: RNG seed.

    Returns:
        float32 array, peak 1.0.
    """
    rng = np.random.default_rng(seed)
    n = max(1, int(seconds * sr))
    t = np.arange(n) / sr
    arr = rng.standard_normal(n) * np.exp(-decay * t)
    peak = float(np.max(np.abs(arr))) or 1.0
    return (arr / peak).astype(np.float32)


# Simplified-Chinese homophone groups (syllable with tone, characters).
# Bundled FALLBACK for machines without pypinyin / empty vocab pools; real
# generation uses pypinyin over the AISHELL vocab pool (M1).
FALLBACK_HOMOPHONES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("yī", ("一", "衣", "医", "依")),
    ("shì", ("是", "事", "市", "式")),
    ("yì", ("意", "易", "义", "异")),
    ("gōng", ("工", "公", "弓", "功")),
    ("jī", ("机", "鸡", "积", "击")),
    ("shí", ("石", "时", "十", "实")),
    ("qì", ("气", "汽", "企", "乞")),
    ("yú", ("鱼", "渔", "于", "余")),
    ("zhī", ("之", "支", "知")),
    ("shēng", ("生", "声", "升")),
    ("zhì", ("制", "治", "质", "智")),
    ("lì", ("力", "立", "利", "例")),
    ("shū", ("书", "输", "舒")),
)


def zh_homophone_pairs(
    pool: Optional[Sequence[str]] = None, n_pairs: int = 200, seed: int = 0
) -> list[dict]:
    """Build Simplified-Chinese homophone character pairs.

    Uses pypinyin (tone-marked syllables) over ``pool`` when available and
    non-empty; otherwise falls back to the bundled ``FALLBACK_HOMOPHONES``
    table. Deterministic given seed.

    Args:
        pool: Character pool (e.g. AISHELL transcript characters).
        n_pairs: Maximum pairs to return.
        seed: RNG seed.

    Returns:
        List of {"syllable", "a", "b", "source"} dicts.
    """
    rng = np.random.default_rng(seed)
    chars: list[str] = []
    try:
        import pypinyin  # lazy: optional dependency
    except ImportError:
        pypinyin = None
    if pool and pypinyin is not None:
        pool_chars = [ch for ch in dict.fromkeys(pool) if "\u4e00" <= ch <= "\u9fff"]
        if pool_chars:
            from pypinyin import Style, pinyin as py_pinyin

            groups: dict[str, list[str]] = {}
            for ch in pool_chars:
                result = py_pinyin(ch, style=Style.TONE, errors="ignore")
                syllable = None
                if result:
                    first = result[0]
                    if isinstance(first, (list, tuple)):
                        syllable = first[0] if first else None
                    elif isinstance(first, str):
                        syllable = first
                if syllable:
                    groups.setdefault(syllable, []).append(ch)
            candidates = []
            for syl, members in sorted(groups.items()):
                if len(members) >= 2:
                    for i in range(len(members)):
                        for j in range(i + 1, len(members)):
                            candidates.append({"syllable": syl, "a": members[i], "b": members[j]})
            if candidates:
                idx = rng.permutation(len(candidates))[: min(n_pairs, len(candidates))]
                for k in idx:
                    candidates[int(k)]["source"] = "pypinyin"
                return [candidates[int(k)] for k in sorted(idx, key=lambda x: int(x))]
    # fallback table
    candidates = []
    for syl, members in FALLBACK_HOMOPHONES:
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                candidates.append({"syllable": syl, "a": members[i], "b": members[j], "source": "fallback"})
    idx = rng.permutation(len(candidates))[: min(n_pairs, len(candidates))]
    return [candidates[int(k)] for k in idx]


def build_anti_context_sets(hotwords: Sequence[str], n_variants: int = 3, seed: int = 0) -> dict:
    """Build the anti-context (false-accept) vocab set from hotwords.

    Reuses ``data.hotwords`` near-miss generation (stub G2P for now; real G2P
    in M1). Zhao-2019 style: every method must report this set.

    Args:
        hotwords: Hotword list (EN or ZH strings).
        n_variants: Near-miss variants per hotword.
        seed: RNG seed.

    Returns:
        Dict with ``hotwords``, ``near_miss`` (word/near_miss pairs) and
        ``stats``.
    """
    from prever_bias.data.hotwords import build_near_miss_pairs

    nm_pairs = build_near_miss_pairs(list(hotwords), n_variants=n_variants, seed=seed)
    return {
        "hotwords": list(hotwords),
        "near_miss": [{"word": w, "near_miss": nm} for w, nm in nm_pairs],
        "stats": {"n_hotwords": len(hotwords), "n_near_miss": len(nm_pairs)},
    }


# ---------------------------------------------------------------------------
# Conversion helpers (unified arrow schema)
# ---------------------------------------------------------------------------

def wav_bytes_from_array(arr: np.ndarray, sr: int) -> bytes:
    """Encode a float array as 16-bit PCM WAV bytes.

    Args:
        arr: 1-D float audio in [-1, 1].
        sr: Sample rate.

    Returns:
        WAV file bytes.
    """
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.asarray(arr, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def array_from_audio_value(value: Any, sr_target: int = 16000) -> tuple[np.ndarray, int]:
    """Decode an HF audio value (bytes dict / array dict / path) to numpy.

    Args:
        value: Audio column value from an HF dataset row.
        sr_target: Resample target (best effort via ``audio.resample``).

    Returns:
        (float32 array, sample_rate) — resampled to ``sr_target`` when the
        source rate differs and resampling is available.

    Raises:
        ValueError: On an undecodable value.
    """
    import soundfile as sf

    arr: Optional[np.ndarray] = None
    sr: Optional[int] = None
    if isinstance(value, dict):
        if value.get("bytes"):
            arr, sr = sf.read(io.BytesIO(value["bytes"]), dtype="float32", always_2d=False)
        elif value.get("array") is not None:
            arr = np.asarray(value["array"], dtype=np.float32)
            sr = int(value.get("sampling_rate", sr_target))
        elif value.get("path"):
            arr, sr = sf.read(value["path"], dtype="float32", always_2d=False)
    elif isinstance(value, (str, Path)):
        arr, sr = sf.read(str(value), dtype="float32", always_2d=False)
    if arr is None or sr is None:
        raise ValueError(f"undecodable audio value: {type(value)}")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=tuple(range(1, arr.ndim)))  # mono mixdown
    if sr != sr_target:
        from prever_bias.audio.resample import resample

        arr = resample(arr, sr, sr_target)
        sr = sr_target
    return arr, sr


def row_to_record(
    row: dict,
    split_hint: str,
    audio_id_prefix: str,
    sr_target: int = 16000,
    id_fields: Sequence[str] = ("audio_id", "id", "file", "utt_id", "query"),
    text_fields: Sequence[str] = ("text", "transcription", "sentence", "label"),
) -> Optional[dict]:
    """Map one HF dataset row to a unified-schema record (defensive).

    Args:
        row: Raw row dict from ``load_dataset`` / parquet.
        split_hint: Split label to stamp (e.g. ``test-clean``).
        audio_id_prefix: Deterministic id prefix (dataset id).
        sr_target: Resample target.
        id_fields: Candidate field names for the utterance id.
        text_fields: Candidate field names for the transcript.

    Returns:
        Unified record dict, or None when the row has no decodable audio or
        empty text.
    """
    audio_value = None
    for key in ("audio", "file", "speech"):
        if key in row and row[key] is not None:
            audio_value = row[key]
            break
    if audio_value is None:
        return None
    text = ""
    for key in text_fields:
        if row.get(key):
            text = str(row[key]).strip()
            break
    if not text:
        return None
    utt_id = ""
    for key in id_fields:
        if row.get(key):
            utt_id = str(row[key])
            break
    try:
        arr, sr = array_from_audio_value(audio_value, sr_target)
    except Exception:
        return None
    if arr.size == 0:
        return None
    audio_id = utt_id or f"{audio_id_prefix}-{abs(hash((split_hint, text))) % 10**12:012d}"
    return {
        "audio_id": f"{audio_id_prefix}:{audio_id}",
        "audio_bytes": wav_bytes_from_array(arr, sr),
        "sampling_rate": sr,
        "text": text,
        "split": split_hint,
        "speaker": str(row.get("speaker_id", row.get("speaker", "")) or ""),
        "duration_s": float(arr.size) / sr,
        "extra": json.dumps({k: row[k] for k in ("chapter_id", "cut_id", "url") if k in row}, ensure_ascii=False),
    }


def unified_features(sr: int = 16000):
    """Build the datasets ``Features`` schema for unified records.

    Args:
        sr: Expected audio sampling rate (documentation only; each record
            carries its own ``sampling_rate`` value).

    Returns:
        ``datasets.Features`` instance (plain columns — no Audio feature, so
        no torchcodec dependency).
    """
    from datasets import Features, Value

    del sr  # per-record sampling_rate column carries the actual value
    return Features(
        {
            "audio_id": Value("string"),
            "audio_bytes": Value("large_binary"),  # 64-bit offsets: >2 GB totals overflow binary
            "sampling_rate": Value("int32"),
            "text": Value("string"),
            "split": Value("string"),
            "speaker": Value("string"),
            "duration_s": Value("float64"),
            "extra": Value("string"),
        }
    )


def records_to_arrow(records: Sequence[dict], out_dir: str | Path, sr: int = 16000) -> dict:
    """Write unified records to a portable arrow dataset on disk.

    Args:
        records: Unified record dicts.
        out_dir: Destination (``Dataset.save_to_disk`` directory).
        sr: Audio sampling rate.

    Returns:
        Stats dict (n_rows, out_dir, size_mb, hours).
    """
    from datasets import Dataset

    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = Dataset.from_list(list(records), features=unified_features(sr))
    ds.save_to_disk(str(out))
    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    hours = sum(float(r["duration_s"]) for r in records) / 3600.0
    return {"n_rows": len(records), "out_dir": str(out), "size_mb": round(size_mb, 1), "hours": round(hours, 6)}


def verify_arrow_dir(dir_path: str | Path, max_audio_checks: int = 5) -> dict:
    """Load a converted arrow dataset and validate schema + audio decodability.

    Args:
        dir_path: ``save_to_disk`` directory.
        max_audio_checks: How many rows to decode-audio check.

    Returns:
        Stats dict (n_rows, hours, size_mb, splits, audio_checks_ok).

    Raises:
        ValueError: On missing fields or undecodable sampled audio.
    """
    from datasets import load_from_disk

    ds = load_from_disk(str(dir_path))
    missing = [f for f in UNIFIED_FIELDS if f not in ds.column_names]
    if missing:
        raise ValueError(f"{dir_path}: missing unified fields {missing}")
    n = ds.num_rows
    hours = sum(ds["duration_s"]) / 3600.0
    splits = sorted(set(ds["split"]))
    size_mb = sum(p.stat().st_size for p in Path(dir_path).rglob("*") if p.is_file()) / 1e6
    import soundfile as sf

    ok = True
    for i in range(min(max_audio_checks, n)):
        try:
            row = ds[int(i)]
            arr, sr_dec = sf.read(io.BytesIO(row["audio_bytes"]), dtype="float32", always_2d=False)
            ok = ok and arr.size > 0 and int(row["sampling_rate"]) == int(sr_dec)
        except Exception:
            ok = False
            break
    if not ok:
        raise ValueError(f"{dir_path}: audio decode check failed")
    return {
        "n_rows": n,
        "hours": round(hours, 6),
        "size_mb": round(size_mb, 1),
        "splits": splits,
        "audio_checks_ok": ok,
    }


# ---------------------------------------------------------------------------
# Source-format parsers (pure, fixture-testable)
# ---------------------------------------------------------------------------

def parse_openslr_archives(html: str, exts: Sequence[str] = ("tar.gz", "zip", "tgz")) -> list[str]:
    """Extract archive download URLs from an OpenSLR page HTML.

    Args:
        html: OpenSLR resource page content.
        exts: Archive extensions to keep.

    Returns:
        Unique archive URLs, deterministic sorted order.
    """
    found = set()
    for url in re.findall(r'href="([^"]+)"', html):
        if any(url.endswith("." + e) or f".{e}" in url for e in exts):
            found.add(url)
    return sorted(found)


def pair_transcripts_and_audio(
    root: str | Path,
    audio_exts: Sequence[str] = (".wav", ".flac", ".mp3"),
    transcript_exts: Sequence[str] = (".trn", ".txt", ".lab", ".trans"),
) -> list[tuple[Path, Path]]:
    """Pair audio files with transcripts by basename under a root.

    Args:
        root: Extracted corpus root.
        audio_exts: Audio file extensions.
        transcript_exts: Transcript file extensions.

    Returns:
        Sorted (audio_path, transcript_path) pairs (deterministic walk).
    """
    root = Path(root)
    audio_by_stem: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in audio_exts:
            audio_by_stem.setdefault(p.stem, p)
    pairs = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in transcript_exts:
            ap = audio_by_stem.get(p.stem)
            if ap is not None:
                pairs.append((ap, p))
    return pairs


def lhotse_cut_fields(cut: dict) -> Optional[dict]:
    """Defensively extract fields from a lhotse-style cut manifest line.

    Args:
        cut: Parsed JSON line of a cuts_*.jsonl.gz manifest.

    Returns:
        Dict with id/text/start/duration/uuid, or None when the cut lacks
        audio-recording or supervision information.
    """
    cut_id = cut.get("id") or cut.get("utterance_id") or cut.get("supervisor_id")
    supervisions = cut.get("supervisions") or []
    text = ""
    start = 0.0
    duration = None
    if supervisions and isinstance(supervisions, list):
        sup = supervisions[0]
        text = str(sup.get("text", "")).strip()
        start = float(sup.get("start", 0.0))
        duration = sup.get("duration")
    recording = cut.get("recording") or cut.get("sources") or {}
    uuid = ""
    if isinstance(recording, dict):
        audio_src = recording.get("audio") if isinstance(recording.get("audio"), dict) else recording
        uuid = str(audio_src.get("id") or audio_src.get("name") or audio_src.get("uuid") or "")
    if not cut_id or not text or not uuid:
        return None
    return {
        "id": str(cut_id),
        "text": text,
        "start": start,
        "duration": float(duration) if duration is not None else None,
        "uuid": uuid,
    }


def convert_paired_wavs(
    pairs: Sequence[tuple[Path, Path]],
    out_dir: str | Path,
    audio_id_prefix: str,
    sr: int = 16000,
    split: str = "test",
    max_rows: Optional[int] = None,
) -> dict:
    """Decode paired audio+transcript files into unified arrow records.

    Args:
        pairs: (audio_path, transcript_path) pairs from pair_transcripts_and_audio.
        out_dir: Arrow destination directory.
        audio_id_prefix: Deterministic id prefix (dataset id).
        sr: Target sample rate.
        split: Split label to stamp (speaker = audio parent directory name).
        max_rows: Optional row cap for smoke-scale conversions.

    Returns:
        Stats dict from records_to_arrow plus ``n_skipped``.
    """
    import soundfile as sf

    records: list[dict] = []
    skipped = 0
    for ap, tp in pairs:
        if max_rows is not None and len(records) >= max_rows:
            break
        text = tp.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            skipped += 1
            continue
        try:
            arr, sr_actual = sf.read(str(ap), dtype="float32", always_2d=False)
        except Exception:
            skipped += 1
            continue
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=tuple(range(1, arr.ndim)))
        if sr_actual != sr:
            from prever_bias.audio.resample import resample

            arr = resample(arr, sr_actual, sr)
        if arr.size == 0:
            skipped += 1
            continue
        records.append(
            {
                "audio_id": f"{audio_id_prefix}:{ap.stem}",
                "audio_bytes": wav_bytes_from_array(arr, sr),
                "sampling_rate": sr,
                "text": text,
                "split": split,
                "speaker": ap.parent.name,
                "duration_s": float(arr.size) / sr,
                "extra": json.dumps({"source_path": str(ap)}, ensure_ascii=False),
            }
        )
    if records:
        stats = records_to_arrow(records, out_dir, sr=sr)
    else:
        stats = {"n_rows": 0, "out_dir": str(out_dir), "size_mb": 0.0, "hours": 0.0}
    stats["n_skipped"] = skipped
    return stats


def convert_lhotse_cuts(
    jsonl_splits: Sequence[tuple[Path, str]],
    tar_paths: Sequence[Path],
    out_dir: str | Path,
    audio_id_prefix: str,
    sr: int = 16000,
    max_rows: Optional[int] = None,
) -> dict:
    """Convert WenetSpeech-style lhotse cuts (jsonl.gz + audio tar.gz) to arrow.

    One sequential pass per audio tar builds a stem->member index; cut
    manifests are then streamed. Cuts whose audio member cannot be found are
    counted in ``n_missing_audio`` (format drift is reported, never guessed).

    Args:
        jsonl_splits: (cuts_*.jsonl.gz path, split label) pairs.
        tar_paths: cuts_*.tar.gz audio archives.
        out_dir: Arrow destination directory.
        audio_id_prefix: Deterministic id prefix (dataset id).
        sr: Target sample rate.
        max_rows: Optional row cap for smoke-scale conversions.

    Returns:
        Stats dict (n_rows, hours, size_mb, n_skipped, n_missing_audio).
    """
    import gzip
    import tarfile

    import soundfile as sf

    member_index: dict[str, tuple[Any, str]] = {}
    open_tars = []
    try:
        for tp in tar_paths:
            tf = tarfile.open(tp, "r:gz")
            open_tars.append(tf)
            for m in tf:
                if m.isfile():
                    member_index.setdefault(Path(m.name).stem, (tf, m.name))
        records: list[dict] = []
        skipped = 0
        missing = 0
        done = False
        for jp, split in jsonl_splits:
            if done:
                break
            with gzip.open(jp, "rt", encoding="utf-8") as f:
                for line in f:
                    if max_rows is not None and len(records) >= max_rows:
                        done = True
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        cut = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    fields = lhotse_cut_fields(cut)
                    if fields is None:
                        skipped += 1
                        continue
                    entry = member_index.get(fields["uuid"])
                    if entry is None:
                        missing += 1
                        continue
                    tf, name = entry
                    try:
                        raw = tf.extractfile(name).read()
                        arr, sr_actual = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    except Exception:
                        skipped += 1
                        continue
                    arr = np.asarray(arr, dtype=np.float32)
                    if arr.ndim > 1:
                        arr = arr.mean(axis=tuple(range(1, arr.ndim)))
                    start_s = int(fields["start"] * sr_actual)
                    end_s = (
                        int((fields["start"] + fields["duration"]) * sr_actual)
                        if fields["duration"] is not None
                        else arr.size
                    )
                    arr = arr[start_s:end_s]
                    if sr_actual != sr:
                        from prever_bias.audio.resample import resample

                        arr = resample(arr, sr_actual, sr)
                    if arr.size == 0:
                        skipped += 1
                        continue
                    records.append(
                        {
                            "audio_id": f"{audio_id_prefix}:{fields['id']}",
                            "audio_bytes": wav_bytes_from_array(arr, sr),
                            "sampling_rate": sr,
                            "text": fields["text"],
                            "split": split,
                            "speaker": "",
                            "duration_s": float(arr.size) / sr,
                            "extra": json.dumps({"cut_id": fields["id"], "uuid": fields["uuid"]}, ensure_ascii=False),
                        }
                    )
    finally:
        for tf in open_tars:
            tf.close()
    if records:
        stats = records_to_arrow(records, out_dir, sr=sr)
    else:
        stats = {"n_rows": 0, "out_dir": str(out_dir), "size_mb": 0.0, "hours": 0.0}
    stats["n_skipped"] = skipped
    stats["n_missing_audio"] = missing
    return stats