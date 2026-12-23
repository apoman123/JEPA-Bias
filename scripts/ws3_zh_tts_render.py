"""WS3 S3.3 — zh TTS pool renderer (piper + edge-tts, resumable).

Renders the word pools needed by the zh insertion pipeline and CAR templates
into a unified cache root (``experiments/data/tts_cache_zh``) using the repo's
``tts_backend`` classes:

- ``piper``  : zh_CN-huayan-medium (local ONNX, 8-worker parallel) — the
  guaranteed-anchor training voice.
- ``edge``   : zh-CN-XiaoxiaoNeural / zh-CN-YunxiNeural / zh-CN-YunyangNeural
  (training) + zh-CN-YunjianNeural (holdout) via edge-tts, concurrency 4,
  multi-pass retry with escalating backoff (the host was rate-limited on edge
  ~850 requests during the EN build; today's probes passed 536/536, but the
  renderer must survive a mid-run block: cached words are never re-requested).

Word pools (mirrors build_experiment_data.py discipline):
- insert-critical: all 1500 core hotwords + homophone nm variants of the
  train/val blocks (insertion sets speak these);
- templates: core + 1000 distractors (CAR template averaging);
- holdout voice renders insert-critical only (never spoken in templates).

Usage (server):
    nohup .venv-gpu/bin/python scripts/ws3_zh_tts_render.py --backend piper \
        > logs/ws3_zh_tts_piper.log 2>&1 &
    nohup .venv-gpu/bin/python scripts/ws3_zh_tts_render.py --backend edge \
        > logs/ws3_zh_tts_edge.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "src"))

from tts_backend import PiperTTSBackend, make_backend  # noqa: E402

VOCAB_NM = REPO / "experiments" / "data" / "vocab" / "vocab_zh_nm.json"
CACHE_ROOT = REPO / "experiments" / "data" / "tts_cache_zh"
PIPER_MODELS = REPO / "experiments" / "data" / "piper_models"
PIPER_VOICE = "zh_CN-huayan-medium"
EDGE_TRAIN_VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunyangNeural",
]
EDGE_HOLDOUT_VOICE = "zh-CN-YunjianNeural"
REPORT = CACHE_ROOT / "_render_report.json"


def word_pools() -> tuple[list[str], list[str], list[str]]:
    """Return (insert_words, template_words, holdout_words), deduped, ordered.

    insert-critical = core hotwords + nm variants of train/val block words;
    templates = core + distractors; holdout = insert-critical (the holdout
    voice is never used for template rendering).

    Returns:
        Tuple of three word lists.
    """
    vocab = json.loads(VOCAB_NM.read_text(encoding="utf-8"))
    core = list(vocab["core"])
    blocks = vocab["blocks"]
    nm_map = vocab["nm_map"]
    nm_words = [
        nm_map[w] for b in ("train", "val") for w in blocks[b] if w in nm_map
    ]
    insert = list(dict.fromkeys(core + nm_words))
    templates = list(dict.fromkeys(core + list(vocab["distractors"])))
    holdout = list(insert)
    return insert, templates, holdout


_WORKER_BACKEND = None


def _piper_init() -> None:
    """Create one piper backend per worker process (lazy ONNX load once)."""
    global _WORKER_BACKEND
    _WORKER_BACKEND = PiperTTSBackend(PIPER_VOICE, PIPER_MODELS, CACHE_ROOT)


def _piper_worker(word: str) -> tuple[str, bool, str]:
    """Render one word with the worker-process piper backend.

    Args:
        word: Word to render (cache hit -> instant).

    Returns:
        (word, ok, error message or "").
    """
    try:
        if _WORKER_BACKEND.has(word):
            return (word, True, "")
        x = _WORKER_BACKEND.synthesize(word)
        if x.size < 800:
            return (word, False, f"too short: {x.size}")
        return (word, True, "")
    except Exception as exc:  # noqa: BLE001
        return (word, False, repr(exc)[:120])


def render_piper(words: list[str], workers: int = 8) -> dict:
    """Render the full pool with local piper (parallel, resumable).

    Args:
        words: Word pool.
        workers: Process-pool size.

    Returns:
        Report dict (n_total, n_cached, n_new, n_failed, failed).
    """
    backend = PiperTTSBackend(PIPER_VOICE, PIPER_MODELS, CACHE_ROOT)
    todo = [w for w in words if not backend.has(w)]
    n_cached = len(words) - len(todo)
    print(f"[piper] pool={len(words)} cached={n_cached} todo={len(todo)}", flush=True)
    failed: list[str] = []
    t0 = time.time()
    if todo:
        with Pool(workers, initializer=_piper_init) as pool:
            for i, (w, ok, err) in enumerate(
                pool.imap_unordered(_piper_worker, todo, chunksize=16), 1
            ):
                if not ok:
                    failed.append(w)
                    print(f"[piper] FAIL {w}: {err}", flush=True)
                if i % 200 == 0:
                    rate = i / max(time.time() - t0, 1e-9)
                    print(f"[piper] {i}/{len(todo)} ({rate:.1f} w/s)", flush=True)
    report = {
        "backend": "piper", "voice": PIPER_VOICE, "n_total": len(words),
        "n_cached": n_cached, "n_new": len(todo) - len(failed),
        "n_failed": len(failed), "failed": failed,
    }
    print(f"[piper] done: {report}", flush=True)
    return report


def render_edge(words: list[str], voice: str, concurrency: int = 4,
                passes: int = 5) -> dict:
    """Render one edge-tts voice with multi-pass retry + backoff.

    Args:
        words: Word pool for this voice.
        voice: edge-tts voice name.
        concurrency: Parallel requests.
        passes: Max retry passes over still-failed words.

    Returns:
        Report dict (n_total, n_cached, n_new, n_failed, failed, passes).
    """
    backend = make_backend(voice, CACHE_ROOT, None)
    todo = [w for w in words if not backend.has(w)]
    n_cached = len(words) - len(todo)
    print(f"[edge:{voice}] pool={len(words)} cached={n_cached} todo={len(todo)}", flush=True)
    # self-test: first word must render or the service is down/blocked
    if todo:
        rep0 = backend.synthesize_many(todo[:3], concurrency=concurrency)
        if rep0["n_new"] == 0 and rep0["n_failed"] > 0:
            print(f"[edge:{voice}] SELF-TEST FAILED, aborting: {rep0}", flush=True)
            return {"backend": "edge", "voice": voice, "n_total": len(words),
                    "n_cached": n_cached, "n_new": 0, "n_failed": len(todo),
                    "failed": todo, "aborted": "self-test"}
        todo = [w for w in todo if not backend.has(w)]
    n_passes = 0
    for p in range(passes):
        if not todo:
            break
        n_passes = p + 1
        print(f"[edge:{voice}] pass {n_passes}: {len(todo)} words to render", flush=True)
        rep = backend.synthesize_many(todo, concurrency=concurrency)
        todo = list(rep["failed"])
        if todo and n_passes < passes:
            wait = min(60 * (2 ** (n_passes - 1)), 600)
            frac = len(todo) / max(1, len(words))
            if frac > 0.5:
                wait = max(wait, 300)  # circuit-breaker: heavy failure -> wait long
            print(f"[edge:{voice}] pass {n_passes} failures={len(todo)}; sleep {wait}s",
                  flush=True)
            time.sleep(wait)
    report = {
        "backend": "edge", "voice": voice, "n_total": len(words),
        "n_cached": n_cached, "n_new": len(words) - len(todo) - n_cached,
        "n_failed": len(todo), "failed": todo, "passes": n_passes,
    }
    print(f"[edge:{voice}] done: failed={len(todo)}", flush=True)
    return report


def merge_report(reports: list[dict]) -> None:
    """Merge per-backend reports into the cache-root report JSON.

    Args:
        reports: List of report dicts to merge (last write wins per key).
    """
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    blob = {}
    if REPORT.exists():
        blob = json.loads(REPORT.read_text(encoding="utf-8"))
    for rep in reports:
        key = f"{rep['backend']}:{rep['voice']}"
        blob[key] = {k: v for k, v in rep.items() if k != "backend"}
        blob[key]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    REPORT.write_text(json.dumps(blob, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[tts] report merged -> {REPORT}", flush=True)


def main() -> int:
    """CLI entry: --backend piper|edge renders the corresponding pool(s)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["piper", "edge"], required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="debug: cap pool size")
    args = parser.parse_args()

    insert, templates, holdout = word_pools()
    reports: list[dict] = []
    if args.backend == "piper":
        pool = list(dict.fromkeys(insert + [w for w in templates if w not in set(insert)]))
        if args.limit:
            pool = pool[: args.limit]
        reports.append(render_piper(pool, workers=args.workers))
    else:
        if args.limit:
            insert = insert[: args.limit]
            templates = templates[: args.limit]
            holdout = holdout[: args.limit]
        for voice in EDGE_TRAIN_VOICES:
            pool = list(dict.fromkeys(insert + [w for w in templates if w not in set(insert)]))
            reports.append(render_edge(pool, voice, concurrency=args.concurrency))
        reports.append(render_edge(holdout, EDGE_HOLDOUT_VOICE, concurrency=args.concurrency))
    merge_report(reports)
    n_fail = sum(r["n_failed"] for r in reports)
    print(f"[tts] ALL DONE failed_total={n_fail}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())