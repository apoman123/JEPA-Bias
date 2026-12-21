"""Dataset download & conversion CLI (docs/datasets.md; proposal §6.6.1).

Runs the benchmark-aligned dataset plan from ``configs/datasets.yaml``:
fetches every source, converts to the unified HF arrow schema
(``data/hf/<id>/``, loadable anywhere via ``Dataset.load_from_disk``), builds
the benchmark-aligned vocab lists, and generates the self-built robustness
assets. Resumable: an already-converted dataset is skipped unless ``--force``.

Modes:
    --list                 manifest + download statistics (what/size/license)
    --plan [--ids a,b]     planned fetches with sources + subset selections
    --download [--ids ...] fetch + convert (resumable; --dry-run to inspect)
    --make-vocabs          Rare5k / earnings entities / AISHELL hotword lists
    --generate-selfbuilt   homophone stress + anti-context + noise/RIR assets
    --verify               validate converted arrow dirs -> outputs manifest

Examples (any machine, after `uv sync`):
    uv run python scripts/download_datasets.py --list
    uv run python scripts/download_datasets.py --download --ids librispeech_rare5k
    uv run python scripts/download_datasets.py --make-vocabs
    uv run python scripts/download_datasets.py --generate-selfbuilt
    uv run python scripts/download_datasets.py --verify
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from prever_bias.data.download import (  # noqa: E402
    build_anti_context_sets,
    convert_lhotse_cuts,
    convert_paired_wavs,
    entity_like_words,
    load_manifest,
    manifest_stats,
    pair_transcripts_and_audio,
    parse_openslr_archives,
    rare_words_from_transcripts,
    records_to_arrow,
    row_to_record,
    synthesize_noise,
    synthesize_rir,
    verify_arrow_dir,
    wav_bytes_from_array,
    zh_homophone_pairs,
    zh_hotword_candidates,
)

DEFAULT_MANIFEST = REPO_ROOT / "configs" / "datasets.yaml"
USER_AGENT = {"User-Agent": "PreVer-Bias-dataset-script/0.1"}


def fetch_text(url: str, timeout: int = 60) -> str:
    """Fetch a URL as text.

    Args:
        url: HTTP(S) URL.
        timeout: Socket timeout seconds.

    Returns:
        Decoded response body.
    """
    req = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def http_download(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    """Stream-download a URL to ``dest`` with progress lines.

    Args:
        url: HTTP(S) URL.
        dest: Destination file path (parents created).
        chunk: Stream chunk size.

    Returns:
        The destination path.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0) or 0)
        done = 0
        t0 = time.time()
        while True:
            block = r.read(chunk)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total:
                rate = done / max(1e-9, time.time() - t0) / 1e6
                print(f"    {dest.name}: {done/1e9:.2f}/{total/1e9:.2f} GB ({rate:.1f} MB/s)", flush=True)
    return dest


def extract_archive(archive: Path, dest: Path) -> Path:
    """Extract a zip/tar(.gz/.bz2/.xz) archive into ``dest``.

    Args:
        archive: Archive file path.
        dest: Extraction root (created).

    Returns:
        The extraction root.
    """
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(dest)
    return dest


def entry_by_id(manifest: dict, ds_id: str) -> dict:
    """Look up one manifest entry by id.

    Args:
        manifest: Loaded manifest.
        ds_id: Dataset id.

    Returns:
        The entry dict.

    Raises:
        KeyError: When the id is unknown.
    """
    for e in manifest["datasets"]:
        if e["id"] == ds_id:
            return e
    raise KeyError(f"unknown dataset id {ds_id!r} (see --list)")


def arrow_dir(output_dir: Path, ds_id: str) -> Path:
    """Arrow destination for a dataset id.

    Args:
        output_dir: Data root (``data/``).
        ds_id: Dataset id.

    Returns:
        ``<output_dir>/hf/<ds_id>``.
    """
    return output_dir / "hf" / ds_id


def stats_file(output_dir: Path, ds_id: str) -> Path:
    """Conversion-stats JSON path for a dataset id.

    Args:
        output_dir: Data root.
        ds_id: Dataset id.

    Returns:
        ``<arrow_dir>/conversion_stats.json``.
    """
    return arrow_dir(output_dir, ds_id) / "conversion_stats.json"


def split_hint_from_relpath(rel: str) -> str:
    """Derive a split label from a repo-relative file path.

    Args:
        rel: POSIX-style relative path inside the HF repo.

    Returns:
        The path token containing test/dev/train, else "train".
    """
    for token in rel.split("/"):
        low = token.lower()
        if "test" in low:
            return token
        if "dev" in low or "valid" in low:
            return token
        if "train" in low:
            return token
    return "train"


def _convert_hf_parquet(raw: Path, ds_id: str, sr: int, max_rows: int | None) -> list[dict]:
    """Convert downloaded HF parquet files to unified records.

    Reads parquet with pyarrow directly: ``load_dataset("parquet")`` decodes
    the ``audio`` column through the datasets Audio feature, which requires
    torchcodec + FFmpeg (docs/datasets.md deliberately avoids that
    dependency). The raw ``struct<bytes, path>`` is decoded with soundfile
    inside :func:`row_to_record` instead.

    Args:
        raw: Snapshot root containing parquet files.
        ds_id: Dataset id (audio_id prefix).
        sr: Target sample rate.
        max_rows: Optional row cap.

    Returns:
        List of unified record dicts.
    """
    import pyarrow.parquet as pq

    records: list[dict] = []
    for pf_path in sorted(raw.rglob("*.parquet")):
        rel = pf_path.relative_to(raw).as_posix()
        split = split_hint_from_relpath(rel)
        pf = pq.ParquetFile(str(pf_path))
        for batch in pf.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                rec = row_to_record(dict(row), split, ds_id, sr_target=sr)
                if rec is not None:
                    records.append(rec)
                if max_rows is not None and len(records) >= max_rows:
                    return records
    return records


def _convert_hf_loader(hf_ids: list[str], ds_id: str, sr: int, max_rows: int | None) -> tuple[list[dict], str]:
    """Convert a script/parquet HF loader dataset to unified records.

    Tries each candidate repo id in order (manifest hf_id, then fallbacks).

    Args:
        hf_ids: Candidate HF dataset ids, in preference order.
        ds_id: Dataset id (audio_id prefix).
        sr: Target sample rate.
        max_rows: Optional row cap.

    Returns:
        (records, used_hf_id).

    Raises:
        RuntimeError: When every candidate fails to load.
    """
    from datasets import load_dataset

    errors = []
    for hid in hf_ids:
        for kwargs in ({}, {"trust_remote_code": True}):
            try:
                ds = load_dataset(hid, **kwargs)
            except Exception as exc:  # noqa: BLE001 - report and try next
                errors.append(f"{hid} {kwargs}: {exc}")
                continue
            records: list[dict] = []
            for split_name, split_ds in ds.items():
                for row in split_ds:
                    rec = row_to_record(dict(row), str(split_name), ds_id, sr_target=sr)
                    if rec is not None:
                        records.append(rec)
                    if max_rows is not None and len(records) >= max_rows:
                        return records, hid
            return records, hid
    raise RuntimeError(f"no HF loader worked for {ds_id}:\n" + "\n".join(errors))


def _select_archives(urls: list[str], hints: list[str], skip: list[str]) -> list[str]:
    """Filter archive URLs by name hints, excluding skip patterns.

    Args:
        urls: Candidate URLs.
        hints: Substrings that mark a URL as wanted (OR).
        skip: Substrings that exclude a URL (e.g. video tarballs).

    Returns:
        Filtered URLs in deterministic order.
    """
    out = []
    for u in urls:
        low = u.lower()
        if any(s in low for s in skip):
            continue
        if not hints or any(h in low for h in hints):
            out.append(u)
    return out


def download_one(entry: dict, output_dir: Path, defaults: dict, force: bool, dry_run: bool, max_rows: int | None) -> dict | None:
    """Fetch + convert one manifest entry (resumable).

    Args:
        entry: Manifest dataset entry.
        output_dir: Data root.
        defaults: Manifest defaults (sample_rate, ...).
        force: Re-convert even when stats exist.
        dry_run: Print the plan without fetching.
        max_rows: Optional row cap for smoke-scale conversions.

    Returns:
        Conversion stats dict, or None for dry-run/skip/selfbuilt/pending.
    """
    ds_id = str(entry["id"])
    status = str(entry.get("status", "downloadable"))
    if status != "downloadable":
        print(f"[{ds_id}] status={status}: nothing to download (use --generate-selfbuilt)")
        return None
    sf = stats_file(output_dir, ds_id)
    if sf.exists() and not force:
        print(f"[{ds_id}] already converted (skip; --force to redo)")
        return json.loads(sf.read_text(encoding="utf-8"))
    source = str(entry.get("source", "none"))
    sr = int(defaults.get("sample_rate", 16000))
    raw = output_dir / "raw" / ds_id
    patterns = entry.get("subset_patterns") or None
    print(f"[{ds_id}] source={source} hf={entry.get('hf_id', '-')} url={entry.get('official_url', '-')}")
    if dry_run:
        print(f"[{ds_id}] DRY-RUN: would fetch into {raw} -> {arrow_dir(output_dir, ds_id)}")
        return None
    t0 = time.time()

    if source == "hf_snapshot":
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=str(entry["hf_id"]),
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(raw),
        )
        records = _convert_hf_parquet(raw, ds_id, sr, max_rows)
        stats = records_to_arrow(records, arrow_dir(output_dir, ds_id), sr=sr) if records else {"n_rows": 0}
    elif source == "hf_loader":
        hf_ids = [str(entry["hf_id"])] + [str(x) for x in (entry.get("fallback_hf_ids") or [])]
        records, used = _convert_hf_loader(hf_ids, ds_id, sr, max_rows)
        print(f"[{ds_id}] loader used: {used}")
        stats = records_to_arrow(records, arrow_dir(output_dir, ds_id), sr=sr) if records else {"n_rows": 0}
    elif source == "openslr_tar":
        html = fetch_text(str(entry["official_url"]))
        archives = parse_openslr_archives(html)
        hints = [str(entry.get("archive_hint", ds_id)).lower()]
        urls = _select_archives(archives, hints, skip=[])
        if not urls:
            urls = archives[:1]
        dest = raw / "archive" / Path(urls[0]).name
        http_download(urls[0], dest)
        extract_archive(dest, raw / "extracted")
        pairs = pair_transcripts_and_audio(raw / "extracted")
        if ds_id == "musan_noise":
            pairs = [(a, t) for a, t in pairs if "noise" in a.as_posix().lower()]
        stats = convert_paired_wavs(pairs, arrow_dir(output_dir, ds_id), ds_id, sr=sr, split="test", max_rows=max_rows)
        shutil.rmtree(raw / "extracted", ignore_errors=True)
    elif source == "hf_snapshot_cuts":
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=str(entry["hf_id"]),
            repo_type="dataset",
            allow_patterns=patterns or ["data/cuts_TEST*", "data/cuts_DEV*"],
            local_dir=str(raw),
        )
        jsonls = sorted(raw.rglob("*.jsonl.gz"))
        tars = sorted(raw.rglob("*.tar.gz"))
        jsonl_splits = [(jp, "test" if "TEST" in jp.name.upper() else "dev") for jp in jsonls]
        stats = convert_lhotse_cuts(jsonl_splits, tars, arrow_dir(output_dir, ds_id), ds_id, sr=sr, max_rows=max_rows)
        shutil.rmtree(raw, ignore_errors=True)
    elif source == "url_archives":
        html = fetch_text(str(entry["official_url"]))
        archives = parse_openslr_archives(html)
        urls = _select_archives(archives, ["audio", "wav", "related"], skip=["video"])
        if not urls:
            raise RuntimeError(f"{ds_id}: no audio archives found on {entry.get('official_url')}")
        for u in urls:
            dest = raw / "downloads" / Path(u).name
            http_download(u, dest)
            extract_archive(dest, raw / "extracted")
        pairs = pair_transcripts_and_audio(raw / "extracted")
        stats = convert_paired_wavs(pairs, arrow_dir(output_dir, ds_id), ds_id, sr=sr, split="test", max_rows=max_rows)
        shutil.rmtree(raw / "extracted", ignore_errors=True)
    else:
        print(f"[{ds_id}] source={source}: no downloader (pending_release?)")
        return None

    stats = {
        **stats,
        "dataset": ds_id,
        "source": source,
        "hf_id": entry.get("hf_id"),
        "official_url": entry.get("official_url"),
        "license": entry.get("license"),
        "elapsed_s": round(time.time() - t0, 1),
        "converted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    sf.parent.mkdir(parents=True, exist_ok=True)
    sf.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{ds_id}] DONE rows={stats.get('n_rows')} hours={stats.get('hours')} -> {sf}")
    return stats


def cmd_list(manifest: dict) -> int:
    """Print the manifest table + download statistics.

    Args:
        manifest: Loaded manifest.

    Returns:
        Exit code 0.
    """
    stats = manifest_stats(manifest)
    print(f"{'id':<24} {'lang':<7} {'status':<16} {'source':<18} {'size (GB)':<12} license")
    for e in manifest["datasets"]:
        size = e.get("size_gb_verified")
        size_s = f"{size}" if size is not None else (e.get("size_note", "-") or "-")[:40]
        print(f"{e['id']:<24} {str(e.get('lang','?')):<7} {str(e.get('status','?')):<16} "
              f"{str(e.get('source','?')):<18} {size_s:<12} {str(e.get('license','-'))[:40]}")
    print(f"\nTOTALS: n={stats['n_datasets']} by_status={stats['by_status']} by_lang={stats['by_lang']}")
    print(f"verified full-repo sizes sum = {stats['size_gb_verified_sum']} GB "
          f"({', '.join(stats['size_gb_verified_ids'])}) — subset selection keeps downloads far smaller")
    print(f"approx-size datasets (measure at download): {stats['size_gb_approx_ids']}")
    print(f"baselines covered by this manifest: {len(stats['baselines_covered'])}")
    return 0


def cmd_plan(manifest: dict, output_dir: Path, ids: list[str] | None) -> int:
    """Print the planned downloads (resumable state included).

    Args:
        manifest: Loaded manifest.
        output_dir: Data root.
        ids: Optional id filter.

    Returns:
        Exit code 0.
    """
    entries = manifest["datasets"]
    if ids:
        entries = [e for e in entries if e["id"] in ids]
    for e in entries:
        ds_id = e["id"]
        done = stats_file(output_dir, ds_id).exists()
        print(f"{ds_id:<24} status={e.get('status','?'):<16} source={e.get('source','?'):<18} "
              f"converted={'YES' if done else 'no'}  patterns={e.get('subset_patterns', '-')}")
    return 0


def cmd_download(manifest: dict, output_dir: Path, defaults: dict, ids: list[str] | None,
                 force: bool, dry_run: bool, max_rows: int | None) -> int:
    """Download + convert selected datasets.

    Args:
        manifest: Loaded manifest.
        output_dir: Data root.
        defaults: Manifest defaults.
        ids: Optional id filter (default: all downloadable).
        force: Re-convert existing.
        dry_run: Inspect only.
        max_rows: Optional row cap.

    Returns:
        Exit code (0 ok, 1 failure).
    """
    entries = manifest["datasets"]
    if ids:
        entries = [entry_by_id(manifest, i) for i in ids]
    else:
        entries = [e for e in entries if e.get("status") == "downloadable"]
    failures = 0
    for e in entries:
        try:
            download_one(e, output_dir, defaults, force, dry_run, max_rows)
        except Exception as exc:  # noqa: BLE001 - per-dataset isolation
            failures += 1
            print(f"[{e['id']}] FAILED: {exc}", file=sys.stderr)
    return 1 if failures else 0


def _load_texts(arrow: Path, split_prefix: str | None = None) -> list[str]:
    """Load transcript texts from a converted arrow dataset.

    Args:
        arrow: Arrow dataset directory.
        split_prefix: Optional split filter (e.g. "train").

    Returns:
        List of text strings.

    Raises:
        FileNotFoundError: When the arrow dir does not exist.
    """
    from datasets import load_from_disk

    if not arrow.exists():
        raise FileNotFoundError(f"{arrow} not converted yet — run --download <id> first")
    ds = load_from_disk(str(arrow))
    if split_prefix:
        ds = ds.filter(lambda ex: str(ex["split"]).startswith(split_prefix))
    return [str(t) for t in ds["text"]]


def cmd_make_vocabs(output_dir: Path) -> int:
    """Build benchmark-aligned vocab lists from converted transcripts.

    Args:
        output_dir: Data root.

    Returns:
        Exit code (0 ok, 1 missing sources).
    """
    voc = output_dir / "vocabs"
    voc.mkdir(parents=True, exist_ok=True)
    failures = 0
    try:
        texts = _load_texts(arrow_dir(output_dir, "librispeech_rare5k"), "train")
        out = rare_words_from_transcripts(texts, n_common=5000, n_rare=5000)
        (voc / "librispeech_rare5k.json").write_text(
            json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"[vocabs] librispeech_rare5k: common={len(out['common'])} rare={len(out['rare'])} "
              f"types={out['n_types']} -> {voc / 'librispeech_rare5k.json'}")
    except (FileNotFoundError, Exception) as exc:  # noqa: BLE001
        failures += 1
        print(f"[vocabs] librispeech_rare5k skipped: {exc}", file=sys.stderr)
    try:
        texts = _load_texts(arrow_dir(output_dir, "contextual_earnings22"))
        ents = entity_like_words(texts, n=500)
        (voc / "earnings_entities.json").write_text(json.dumps(ents, ensure_ascii=False), encoding="utf-8")
        print(f"[vocabs] earnings_entities: {len(ents)} -> {voc / 'earnings_entities.json'}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"[vocabs] earnings_entities skipped: {exc}", file=sys.stderr)
    try:
        texts = _load_texts(arrow_dir(output_dir, "aishell1"))
        cands = zh_hotword_candidates(texts, n=1000, min_freq=3)
        (voc / "aishell_hotwords.json").write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
        print(f"[vocabs] aishell_hotwords: {len(cands)} -> {voc / 'aishell_hotwords.json'}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"[vocabs] aishell_hotwords skipped: {exc}", file=sys.stderr)
    return 1 if failures else 0


def cmd_generate_selfbuilt(output_dir: Path, defaults: dict, n_pairs: int = 300) -> int:
    """Generate the self-built robustness/vocab assets (no network needed).

    Args:
        output_dir: Data root.
        defaults: Manifest defaults (sample_rate).
        n_pairs: Homophone pair cap.

    Returns:
        Exit code 0.
    """
    sb = output_dir / "selfbuilt"
    sb.mkdir(parents=True, exist_ok=True)
    sr = int(defaults.get("sample_rate", 16000))

    # 1) zh homophone stress (pypinyin over AISHELL pool when available)
    pool = None
    try:
        texts = _load_texts(arrow_dir(output_dir, "aishell1"))
        pool = "".join(texts)
    except Exception:
        print("[selfbuilt] AISHELL pool unavailable -> bundled fallback table")
    pairs = zh_homophone_pairs(pool, n_pairs=n_pairs, seed=0)
    d = sb / "zh_homophone_stress"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    sources = {p["source"] for p in pairs}
    print(f"[selfbuilt] zh_homophone_stress: {len(pairs)} pairs (source={sources}) -> {d / 'pairs.json'}")

    # 2) anti-context sets from available hotword lists
    hotwords: list[str] = []
    for fname in ("aishell_hotwords.json", "librispeech_rare5k.json", "earnings_entities.json"):
        p = output_dir / "vocabs" / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            hotwords.extend(data["rare"] if isinstance(data, dict) and "rare" in data else data)
            break
    if not hotwords:
        hotwords = ["alpha", "beta", "gamma", "delta", "cuda", "tensor", "vector", "matrix"]
        print("[selfbuilt] no vocab lists yet -> synthetic demo hotwords")
    ac = build_anti_context_sets(hotwords[:500], n_variants=3, seed=0)
    d = sb / "anti_context"
    d.mkdir(parents=True, exist_ok=True)
    (d / "near_miss.json").write_text(json.dumps(ac, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[selfbuilt] anti_context: {ac['stats']} -> {d / 'near_miss.json'}")

    # 3) noise/RIR assets (deterministic, seeded)
    records = []
    for i in range(30):
        kind = ("white", "pink", "brown")[i % 3]
        arr = synthesize_noise(10.0, sr=sr, kind=kind, seed=1000 + i)
        records.append({
            "audio_id": f"noise_rir_aug:noise-{i:03d}-{kind}",
            "audio_bytes": wav_bytes_from_array(arr, sr),
            "sampling_rate": sr,
            "text": f"synthetic-{kind}-noise",
            "split": "train",
            "speaker": "",
            "duration_s": float(arr.size) / sr,
            "extra": json.dumps({"kind": kind, "seed": 1000 + i}),
        })
    for i in range(10):
        arr = synthesize_rir(1.0, sr=sr, decay=6.0 + i, seed=2000 + i)
        records.append({
            "audio_id": f"noise_rir_aug:rir-{i:03d}",
            "audio_bytes": wav_bytes_from_array(arr, sr),
            "sampling_rate": sr,
            "text": "synthetic-rir",
            "split": "train",
            "speaker": "",
            "duration_s": float(arr.size) / sr,
            "extra": json.dumps({"kind": "rir", "seed": 2000 + i}),
        })
    stats = records_to_arrow(records, sb / "noise_rir_aug" / "arrow", sr=sr)
    print(f"[selfbuilt] noise_rir_aug: rows={stats['n_rows']} -> {sb / 'noise_rir_aug' / 'arrow'}")
    return 0


def cmd_verify(manifest: dict, output_dir: Path, ids: list[str] | None) -> int:
    """Verify converted arrow dirs and write outputs/dataset_manifest.json.

    Args:
        manifest: Loaded manifest.
        output_dir: Data root.
        ids: Optional id filter.

    Returns:
        Exit code (0 ok, 1 verification failure).
    """
    entries = manifest["datasets"]
    if ids:
        entries = [entry_by_id(manifest, i) for i in ids]
    results: dict[str, dict] = {}
    failures = 0
    for e in entries:
        ds_id = e["id"]
        arrow = arrow_dir(output_dir, ds_id)
        sb_arrow = output_dir / "selfbuilt" / ds_id / "arrow"
        target = arrow if arrow.exists() else (sb_arrow if sb_arrow.exists() else None)
        if target is None:
            print(f"[{ds_id}] not converted yet — skipped")
            continue
        try:
            results[ds_id] = verify_arrow_dir(target)
            print(f"[{ds_id}] OK rows={results[ds_id]['n_rows']} hours={results[ds_id]['hours']} "
                  f"size_mb={results[ds_id]['size_mb']} splits={results[ds_id]['splits']}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[{ds_id}] VERIFY FAILED: {exc}", file=sys.stderr)
    totals = {
        "n_datasets": len(results),
        "rows": sum(r["n_rows"] for r in results.values()),
        "hours": round(sum(r["hours"] for r in results.values()), 2),
        "size_mb": round(sum(r["size_mb"] for r in results.values()), 1),
    }
    out = REPO_ROOT / "outputs" / "dataset_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "datasets": results, "totals": totals}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[totals] {totals}\n[manifest] {out}")
    return 1 if failures else 0


def main() -> int:
    """Parse args and dispatch to the requested mode.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "data"))
    parser.add_argument("--list", action="store_true", help="show manifest + statistics")
    parser.add_argument("--plan", action="store_true", help="show planned downloads")
    parser.add_argument("--download", action="store_true", help="fetch + convert")
    parser.add_argument("--make-vocabs", action="store_true", help="build vocab lists from transcripts")
    parser.add_argument("--generate-selfbuilt", action="store_true", help="build self-built assets")
    parser.add_argument("--verify", action="store_true", help="verify converted arrow dirs")
    parser.add_argument("--ids", default=None, help="comma-separated dataset ids")
    parser.add_argument("--force", action="store_true", help="re-convert even if done")
    parser.add_argument("--dry-run", action="store_true", help="with --download: inspect only")
    parser.add_argument("--max-rows", type=int, default=None, help="row cap per dataset (smoke-scale)")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    output_dir = Path(args.output_dir)
    defaults = manifest["defaults"]
    ids = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else None

    if args.list:
        return cmd_list(manifest)
    if args.plan:
        return cmd_plan(manifest, output_dir, ids)
    if args.download:
        return cmd_download(manifest, output_dir, defaults, ids, args.force, args.dry_run, args.max_rows)
    if args.make_vocabs:
        return cmd_make_vocabs(output_dir)
    if args.generate_selfbuilt:
        return cmd_generate_selfbuilt(output_dir, defaults)
    if args.verify:
        return cmd_verify(manifest, output_dir, ids)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())