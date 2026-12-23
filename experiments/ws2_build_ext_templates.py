"""WS2 prep: CAR templates for the rare_extra pool extension (N=2000 fairness).

The v2 CAR baseline scores candidates by mel-coverage similarity against
per-word TTS templates. The shipped template cache covers only the base
pool (core + distractors = 1500 words). The WS2 S2.5 distractor sweep
extends the pool to N=2000 via ``ws2_arms.rare_extra_words`` (3359 Rare5k
words); without templates, most N=2000 distractors would silently score
0.0 for the CAR arms while the disc-head arms score them properly -- an
unfair comparison. This script synthesizes piper templates for every
rare_extra word with the EXACT protocol of
``car_baseline.build_templates_seq`` (4 piper voices, resample-to-40,
mean, float32) and saves them to a SEPARATE cache npz that
``run_v2_core.build_ctx`` merges when present (guarded; zero effect on
pre-WS2 behavior until this file exists).

Usage (server, CPU-only, no GPU needed):
    .venv-gpu/bin/python experiments/ws2_build_ext_templates.py [--workers 12]

Idempotent: an existing complete cache is a no-op; an incomplete cache
resumes with only the missing words.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, log

EXT_CACHE = DATA_DIR / "car_templates_e2e_seq_ext.npz"
VOICES = ["piper:en_US-lessac-high", "piper:en_US-ryan-medium",
          "piper:en_US-amy-medium", "piper:en_US-danny-low"]
TARGET_LEN = 40

# Per-worker process state (filled by the Pool initializer).
_W: dict = {}


def _init_worker() -> None:
    """Build the shared frontend + voice backends once per worker process."""
    import scoring
    from tts_backend import make_backend

    _W["frontend"] = scoring.make_frontend()
    _W["backends"] = [
        make_backend(v, DATA_DIR / "piper_cache", DATA_DIR / "piper_models")
        for v in VOICES
    ]


def _build_one(word: str) -> tuple[str, np.ndarray | None]:
    """Synthesize + pool one word's template (worker function).

    Mirrors ``car_baseline.build_templates_seq`` per word: render with
    every voice, log-mel each rendering, resample to TARGET_LEN, average,
    cast float32.

    Args:
        word: The rare_extra word to render.

    Returns:
        (word, template) with template shape (n_mels, TARGET_LEN); the
        template is None when every voice failed to render (counted and
        logged by the caller).
    """
    import torch

    import car_baseline

    frontend = _W["frontend"]
    seqs = []
    for backend in _W["backends"]:
        try:
            wav = backend.synthesize(word)
            mel = frontend(
                torch.from_numpy(np.asarray(wav, dtype=np.float32))
                .unsqueeze(0)
            ).numpy()[0]
            seqs.append(mel)
        except Exception as exc:  # noqa: BLE001 - report, never crash pool
            log(f"ext templates: backend failed on {word!r}: {exc}")
    if not seqs:
        return word, None
    template = np.mean(
        np.stack([car_baseline._resample_mel(s, TARGET_LEN) for s in seqs]),
        axis=0,
    ).astype(np.float32)
    return word, template


def main() -> int:
    """Build (or resume) the rare_extra CAR template cache.

    Returns:
        Exit code (0 ok; raises on vocabulary/leak problems).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--force", action="store_true",
                        help="rebuild even when the cache is complete")
    args = parser.parse_args()

    import ws2_arms

    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    all_words = ws2_arms.rare_extra_words(vocab)
    log(f"ext templates: {len(all_words)} rare_extra words -> {EXT_CACHE}")

    existing: dict[str, np.ndarray] = {}
    if EXT_CACHE.exists():
        blob = np.load(EXT_CACHE, allow_pickle=True)
        existing = {str(w): blob[f"seq_{i}"]
                    for i, w in enumerate(blob["words"])}
    if EXT_CACHE.exists() and not args.force:
        have = set(existing) & set(all_words)
        if len(have) == len(all_words):
            log(f"ext templates: cache complete ({len(have)} words); no-op")
            return 0
        log(f"ext templates: cache has {len(have)}/{len(all_words)}; "
            f"resuming with the missing words")
    todo = [w for w in all_words if w not in existing]

    done: dict[str, np.ndarray] = dict(existing)
    failures: list[str] = []
    from multiprocessing import Pool

    with Pool(processes=args.workers, initializer=_init_worker) as pool:
        for i, (w, tpl) in enumerate(pool.imap_unordered(_build_one, todo,
                                                         chunksize=16), 1):
            if tpl is None:
                failures.append(w)
                continue
            done[w] = tpl
            if i % 250 == 0:
                log(f"ext templates: {i}/{len(todo)} done "
                    f"({len(done)} total cached)")

    ordered = [w for w in all_words if w in done]
    EXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = EXT_CACHE.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        words=np.asarray(ordered),
        **{f"seq_{i}": done[w] for i, w in enumerate(ordered)},
    )
    tmp.replace(EXT_CACHE)
    log(f"ext templates: saved {len(ordered)}/{len(all_words)} -> {EXT_CACHE}"
        + (f"; FAILED: {len(failures)}" if failures else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())