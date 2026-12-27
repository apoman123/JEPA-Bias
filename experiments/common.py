"""Shared paths, GPU guard, and IO helpers for JEPA-Bias experiments.

Experiment code lives under ``experiments/`` and is deliberately kept out of
the ``src/jepa_bias`` package: it drives the repo's pipeline modules at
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
    from jepa_bias.training.train_verifier import set_global_seed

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


# --------------------------------------------------------------------------
# WS-D scaling ladder wiring (D1.2): model-size CLI args shared by
# train_verifier_exp.py / train_verifier_zh.py. Overrides land in the
# A16-style flat ``model`` section of the config dict, which
# VerifierConfig.from_dict maps onto d_model/n_layers/n_heads/ffn_mult/
# patch_frames/pred_n_layers (wins over encoder/predictor sections).
# --------------------------------------------------------------------------

SIZE_FLAG_KEYS = {
    "d_model": "d_model",
    "n_layers": "n_layers",
    "n_heads": "n_heads",
    "pred_n_layers": "pred_n_layers",
    "mask_pred_n_layers": "mask_pred_n_layers",
    "patch_frames": "patch_frames",
    "ffn_mult": "ffn_mult",
}


def add_size_args(parser) -> None:
    """Register the model-size flags on an argparse parser.

    Args:
        parser: The argparse parser to extend.
    """
    parser.add_argument("--d-model", type=int, default=None,
                        help="Encoder/predictor width d_model (ladder: 192/384/768)")
    parser.add_argument("--n-layers", type=int, default=None,
                        help="Encoder depth n_layers (ladder: 4/6/12)")
    parser.add_argument("--n-heads", type=int, default=None,
                        help="Attention head count (ladder: 6/8/12)")
    parser.add_argument("--pred-n-layers", type=int, default=None,
                        help="Predictor depth (PIN to 4 on the scaling ladder "
                         "to keep total params in the ~50-100M budget)")
    parser.add_argument("--mask-pred-n-layers", type=int, default=None,
                        help="Pretrain-only masked-predictor depth (PIN to 4 "
                         "on the scaling ladder; unused during verifier training)")
    parser.add_argument("--patch-frames", type=int, default=None,
                        help="Encoder patch width in frames (odd; RC1 axis: 3->1)")
    parser.add_argument("--ffn-mult", type=int, default=None,
                        help="FFN expansion multiplier (default 2)")
    parser.add_argument("--config-override", type=str, default=None,
                        help="JSON dict deep-merged into the config (any "
                         "VerifierConfig.from_dict section, e.g. "
                         "'{\"model\": {\"d_model\": 384}}' or "
                         "'{\"training\": {\"steps\": 100}}')")


def _deep_merge(base: dict, over: dict) -> dict:
    """Recursively merge ``over`` into ``base`` (returns a new dict).

    Args:
        base: Base mapping.
        over: Mapping whose values win; nested dicts are merged.

    Returns:
        The merged dict.
    """
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def apply_size_args(cfg: dict, args) -> dict:
    """Apply model-size CLI flags + JSON overrides onto a config dict in place.

    Flag values and the ``--config-override`` JSON are merged into
    ``cfg["model"]`` (A16-style flat section); an override dict may also
    carry other top-level sections (encoder/training/...), which are
    deep-merged directly.

    Args:
        cfg: Config dict (mutated in place; also returned).
        args: Parsed argparse namespace carrying the size flags.

    Returns:
        The mutated config dict.
    """
    model_over: dict = {}
    for flag, key in SIZE_FLAG_KEYS.items():
        val = getattr(args, flag.replace("-", "_"), None)
        if val is not None:
            model_over[key] = val
    raw = getattr(args, "config_override", None)
    if raw:
        override = json.loads(raw)
        if not isinstance(override, dict):
            raise ValueError("--config-override must be a JSON object")
        model_part = override.pop("model", None)
        if isinstance(model_part, dict):
            model_over.update(model_part)
        merged = _deep_merge(cfg, override)
        cfg.clear()
        cfg.update(merged)
    if model_over:
        cfg["model"] = _deep_merge(cfg.get("model", {}) or {}, model_over)
    return cfg