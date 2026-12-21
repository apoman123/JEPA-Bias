"""Ablation matrix loading and config override merging (proposal §6.5).

The matrix is declarative YAML (``configs/ablations.yaml``): each spec names a
design axis (A1..A18 core/robustness, S1..S4 stress), each level carries
dot-keyed overrides merged into the run config. ``runner.py`` expands
specs x levels x seeds into concrete runs and injects a pipeline callable, so
the same matrix drives the synthetic demo today and the real M1+ pipeline
later.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

FAMILIES = ("core", "robustness", "stress")


@dataclass(frozen=True)
class AblationLevel:
    """One level of an ablation axis with its config overrides.

    Attributes:
        id: Short level identifier (unique within a spec).
        overrides: Dot-keyed config overrides, e.g. ``training.control_windows``.
    """

    id: str
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AblationSpec:
    """One ablation axis: levels x seeds define the runs to execute.

    Attributes:
        name: Spec name (e.g. ``A7_control_windows``).
        family: One of ``core`` / ``robustness`` / ``stress``.
        description: What failure mode or design question this axis probes.
        levels: Ordered levels; the first level is the comparison reference.
        seeds: Seed list (>= 3 for real runs per Gate 4).
        dataset: Optional dataset id binding (None = matrix default).
        base_model: Optional base model binding.
        criteria: Optional pass/fail criterion text (proposal Gate refs).
    """

    name: str
    family: str
    description: str
    levels: tuple[AblationLevel, ...]
    seeds: tuple[int, ...] = (0, 1, 2)
    dataset: str | None = None
    base_model: str | None = None
    criteria: str | None = None


@dataclass(frozen=True)
class AblationMatrix:
    """A loaded ablation matrix plus its defaults.

    Attributes:
        source: Path the matrix was loaded from (or ``<inline>``).
        defaults: Default keys applied to every spec (seeds, dataset, ...).
        specs: Ordered tuple of ablation specs.
    """

    source: str
    defaults: dict[str, Any]
    specs: tuple[AblationSpec, ...]


def _coerce_spec(raw: dict, defaults: dict) -> AblationSpec:
    """Build an AblationSpec from a YAML mapping, applying defaults.

    Args:
        raw: One ``specs:`` entry.
        defaults: Matrix-level defaults (seeds/dataset/base_model).

    Returns:
        Validated spec.

    Raises:
        ValueError: On unknown family, empty/duplicate levels, missing name.
    """
    name = str(raw.get("name", "")).strip()
    if not name:
        raise ValueError("spec: missing 'name'")
    family = str(raw.get("family", "core"))
    if family not in FAMILIES:
        raise ValueError(f"spec {name}: unknown family {family!r} (allowed: {FAMILIES})")
    levels_raw = raw.get("levels") or []
    if not levels_raw:
        raise ValueError(f"spec {name}: needs at least one level")
    levels = tuple(
        AblationLevel(id=str(lv["id"]), overrides=dict(lv.get("overrides") or {}))
        for lv in levels_raw
    )
    ids = [lv.id for lv in levels]
    if len(set(ids)) != len(ids):
        raise ValueError(f"spec {name}: duplicate level ids {ids}")
    seeds = tuple(int(s) for s in (raw.get("seeds") or defaults.get("seeds") or (0, 1, 2)))
    if not seeds:
        raise ValueError(f"spec {name}: empty seeds")
    return AblationSpec(
        name=name,
        family=family,
        description=str(raw.get("description", "")),
        levels=levels,
        seeds=seeds,
        dataset=raw.get("dataset", defaults.get("dataset")),
        base_model=raw.get("base_model", defaults.get("base_model")),
        criteria=raw.get("criteria"),
    )


def load_matrix(path: str | Path) -> AblationMatrix:
    """Load an ablation matrix YAML.

    Args:
        path: YAML file with optional ``defaults:`` and ``specs:`` keys.

    Returns:
        Parsed matrix with defaults applied to every spec.

    Raises:
        ValueError: On missing/duplicate specs or invalid entries.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    defaults = dict(raw.get("defaults") or {})
    specs_raw = raw.get("specs") or []
    if not specs_raw:
        raise ValueError(f"{path}: matrix has no specs")
    specs = tuple(_coerce_spec(s, defaults) for s in specs_raw)
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate spec names {names}")
    return AblationMatrix(source=str(path), defaults=defaults, specs=specs)


def merge_overrides(base: dict, overrides: dict) -> dict:
    """Deep-merge dot-keyed overrides into a copy of ``base``.

    Args:
        base: Nested config dict (never mutated).
        overrides: Dot-keyed overrides, e.g. ``{"training.steps": 2}``.

    Returns:
        New merged dict.

    Raises:
        ValueError: When a dot path collides with a non-dict node.
    """
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        parts = key.split(".")
        node = out
        for part in parts[:-1]:
            nxt = node.get(part)
            if nxt is None:
                nxt = {}
                node[part] = nxt
            if not isinstance(nxt, dict):
                raise ValueError(f"override key {key!r} collides with non-dict at {part!r}")
            node = nxt
        node[parts[-1]] = copy.deepcopy(value)
    return out


def expand_runs(matrix: AblationMatrix) -> list[dict]:
    """Expand the matrix into concrete runs (spec x level x seed).

    Args:
        matrix: Loaded matrix.

    Returns:
        List of run dicts with keys: run_id, spec, family, level, seed,
        reference, overrides, config, dataset, base_model. The first level of
        each spec is marked ``reference=True`` (paired-diff baseline).
    """
    base_config = dict(matrix.defaults.get("config") or {})
    runs = []
    for spec in matrix.specs:
        for li, level in enumerate(spec.levels):
            for seed in spec.seeds:
                runs.append(
                    {
                        "run_id": f"{spec.name}__{level.id}__s{seed}",
                        "spec": spec.name,
                        "family": spec.family,
                        "level": level.id,
                        "seed": seed,
                        "reference": li == 0,
                        "overrides": dict(level.overrides),
                        "config": merge_overrides(base_config, level.overrides),
                        "dataset": spec.dataset,
                        "base_model": spec.base_model,
                    }
                )
    return runs


def sweep_spec(
    name: str,
    family: str,
    axis: str,
    levels: Sequence[tuple[str, Any]],
    base_overrides: dict | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    description: str = "",
) -> AblationSpec:
    """Build a single-axis sweep spec programmatically.

    Args:
        name: Spec name.
        family: core/robustness/stress.
        axis: Dot-key being swept (each level overrides this key).
        levels: Sequence of (level_id, value) pairs for ``axis``.
        base_overrides: Extra overrides applied to every level.
        seeds: Seed tuple.
        description: Spec description.

    Returns:
        Constructed AblationSpec.
    """
    base_overrides = dict(base_overrides or {})
    return AblationSpec(
        name=name,
        family=family,
        description=description or f"sweep {axis}",
        levels=tuple(
            AblationLevel(id=str(lid), overrides={**base_overrides, axis: val})
            for lid, val in levels
        ),
        seeds=tuple(int(s) for s in seeds),
    )