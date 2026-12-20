"""Shared fixtures and marker auto-assignment for the PreVer-Bias test suite.

Tests are marked by directory: tests/unit -> ``unit``, tests/integration ->
``integration``, tests/system -> ``system`` (see pyproject markers).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.data.synthetic import make_synthetic_background

REPO_ROOT = Path(__file__).resolve().parents[1]


def pytest_collection_modifyitems(config, items):  # noqa: ANN001, ANN201
    """Attach suite markers based on the test file location."""
    for item in items:
        path = str(item.fspath)
        if "\\unit\\" in path or "/unit/" in path:
            item.add_marker(pytest.mark.unit)
        elif "\\integration\\" in path or "/integration/" in path:
            item.add_marker(pytest.mark.integration)
        elif "\\system\\" in path or "/system/" in path:
            item.add_marker(pytest.mark.system)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Repository root directory."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def smoke_cfg() -> dict:
    """Parsed configs/smoke.yaml."""
    with open(REPO_ROOT / "configs" / "smoke.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def tiny_frontend() -> LogMelFrontend:
    """Small frontend for fast tests: 16 mels, 10 ms frames, 160-sample FFT."""
    return LogMelFrontend(sample_rate=16000, n_fft=160, hop=80, n_mels=16)


@pytest.fixture
def bg_2s() -> np.ndarray:
    """Deterministic 2 s synthetic background (16 kHz)."""
    return make_synthetic_background(2.0, sample_rate=16000, seed=0)