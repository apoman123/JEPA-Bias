"""Shared paths, GPU guard, and IO helpers for PreVer-Bias experiments.

Experiment code lives under ``experiments/`` and is deliberately kept out of
the ``src/prever_bias`` package: it drives the repo's pipeline modules at
scaled-down experimental configurations (see experiments/PLAN.md).

Every GPU experiment must pin exactly one visible GPU via
``CUDA_VISIBLE_DEVICES`` (project constraint: gpu1 only on the experiment
server); :func:`get_device` enforces that and fails fast otherwise.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DATA_DIR = REPO_ROOT / "experiments" / "data"
OUT_DIR = REPO_ROOT / "outputs" / "experiments"

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 4.0  # equal-length constraint for verifier batches (repo)


def ensure_dirs() -> None:
    """Create the experiment data/output roots if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> tuple[str, str]:
    """Return (device_string, gpu_name) after enforcing the single-GPU rule.

    Returns:
        Tuple ("cuda", <gpu name>) when exactly one CUDA device is visible.

    Raises:
        RuntimeError: When CUDA_VISIBLE_DEVICES is unset, CUDA is missing,
            or more than one device is visible (experiments must not touch
            other GPUs).
    """
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError(
            "experiments must pin GPUs: run with CUDA_VISIBLE_DEVICES set "
            "(project constraint: gpu1 only)"
        )
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_VISIBLE_DEVICES is set but torch.cuda is unavailable")
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(f"expected exactly 1 visible GPU, got {count}")
    return "cuda", torch.cuda.get_device_name(0)


def set_seed(seed: int) -> None:
    """Seed all RNGs through the repo helper plus torch.cuda seeds.

    Args:
        seed: Integer seed.
    """
    from prever_bias.training.train_verifier import set_global_seed

    set_global_seed(seed)
    import torch

    torch.cuda.manual_seed_all(seed)


def log(msg: str) -> None:
    """Print a timestamped experiment log line (flushed).

    Args:
        msg: Message body.
    """
    stamp = datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")
    print(f"[exp {stamp}] {msg}", flush=True)


def write_json(path: str | Path, obj: object) -> Path:
    """Write JSON (indent=2, ensure_ascii=False), creating parents.

    Args:
        path: Destination file.
        obj: JSON-serializable object.

    Returns:
        The destination path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return path


def read_json(path: str | Path) -> object:
    """Read a JSON file written by :func:`write_json`.

    Args:
        path: Source file.

    Returns:
        Parsed object.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Timer:
    """Context manager recording elapsed seconds into ``.elapsed``."""

    def __init__(self) -> None:
        """Initialize an unstarted timer."""
        self.elapsed = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "Timer":
        """Start the timer.

        Returns:
            Self.
        """
        self._t0 = time.time()
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop the timer and store elapsed seconds."""
        self.elapsed = time.time() - self._t0