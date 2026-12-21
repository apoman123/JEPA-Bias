"""Condition-alignment checker (proposal §6.6.5 strictness clause).

Every PreVer-Bias run compared against a competitor's published numbers must
satisfy that competitor's benchmark conditions on every specified dimension
(dataset+splits, base model, vocab protocol, distractor sweep, metrics,
decoding modes, seeds, anti-context). ``check_alignment`` turns the YAML
profiles (``configs/experiment_conditions.yaml``) into mechanical violations —
the rigor is enforced in CI, not just documented.

Deviations are only allowed as declared extensions (see ``our_protocol`` in
the YAML) and must be recorded in the experiment ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass(frozen=True)
class ConditionProfile:
    """One benchmark's published experimental conditions.

    Attributes:
        id: Profile key (e.g. ``cbias_unified``).
        source: Grounding citation (paper/survey).
        datasets: Dataset ids the benchmark evaluates on.
        splits: Optional dataset -> required split labels.
        base_models: Accepted base model names (empty = paper-internal).
        freeze_base_model: Whether the base model must be frozen.
        vocab_protocol: Vocab construction protocol string.
        metrics: Required e2e metric names.
        decoding_modes: Decoding modes that must be reported.
        distractor_sweep: Distractor counts the sweep must cover.
        seeds_min: Minimum seeds per config.
        anti_context_required: Whether anti-context must be reported.
        pending_verification: Unresolved specifics (M1 checklist).
    """

    id: str
    source: str
    datasets: tuple[str, ...] = ()
    splits: dict[str, tuple[str, ...]] = field(default_factory=dict)
    base_models: tuple[str, ...] = ()
    freeze_base_model: bool = True
    vocab_protocol: str = ""
    metrics: tuple[str, ...] = ()
    decoding_modes: tuple[str, ...] = ()
    distractor_sweep: tuple[int, ...] = ()
    seeds_min: int = 3
    anti_context_required: bool = False
    pending_verification: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunSpec:
    """One planned experiment run to be checked against profiles.

    Attributes:
        profile_id: Profile this run targets for comparison.
        dataset: Dataset id used by the run.
        split: Split label used.
        base_model: Base model name.
        metrics: Metric names the run reports.
        decoding_modes: Decoding modes reported.
        distractor_ns: Distractor counts covered.
        seeds: Seed count.
        anti_context: Whether anti-context is reported.
        vocab_protocol: Vocab construction protocol string used.
    """

    profile_id: str
    dataset: str
    split: str
    base_model: str
    metrics: tuple[str, ...]
    decoding_modes: tuple[str, ...]
    distractor_ns: tuple[int, ...]
    seeds: int
    anti_context: bool
    vocab_protocol: str = ""


def load_profiles(path: str | Path) -> dict[str, ConditionProfile]:
    """Load condition profiles from YAML.

    Args:
        path: ``configs/experiment_conditions.yaml``.

    Returns:
        Mapping profile id -> ConditionProfile.

    Raises:
        ValueError: On missing ``profiles`` key or unknown fields.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    profiles_raw = raw.get("profiles") or {}
    if not profiles_raw:
        raise ValueError(f"{path}: no profiles defined")
    known = {
        "source", "datasets", "splits", "base_models", "freeze_base_model",
        "vocab_protocol", "metrics", "decoding_modes", "distractor_sweep",
        "seeds_min", "anti_context_required", "pending_verification",
    }
    out: dict[str, ConditionProfile] = {}
    for pid, entry in profiles_raw.items():
        unknown = set(entry or {}) - known
        if unknown:
            raise ValueError(f"profile {pid}: unknown fields {sorted(unknown)}")
        entry = entry or {}
        out[str(pid)] = ConditionProfile(
            id=str(pid),
            source=str(entry.get("source", "")),
            datasets=tuple(str(d) for d in (entry.get("datasets") or ())),
            splits={str(k): tuple(str(s) for s in v) for k, v in (entry.get("splits") or {}).items()},
            base_models=tuple(str(b) for b in (entry.get("base_models") or ())),
            freeze_base_model=bool(entry.get("freeze_base_model", True)),
            vocab_protocol=str(entry.get("vocab_protocol", "")),
            metrics=tuple(str(m) for m in (entry.get("metrics") or ())),
            decoding_modes=tuple(str(d) for d in (entry.get("decoding_modes") or ())),
            distractor_sweep=tuple(int(n) for n in (entry.get("distractor_sweep") or ())),
            seeds_min=int(entry.get("seeds_min", 3)),
            anti_context_required=bool(entry.get("anti_context_required", False)),
            pending_verification=tuple(str(p) for p in (entry.get("pending_verification") or ())),
        )
    return out


def check_alignment(run: RunSpec, profile: ConditionProfile) -> list[str]:
    """Check one run against one profile; return human-readable violations.

    Rules (hard): dataset must be in the profile's dataset set; required
    splits must match when specified; base model must be accepted (when the
    profile lists any); all required metrics must be reported; all decoding
    modes must be reported; distractor coverage must include the profile
    sweep; seeds >= seeds_min; anti-context when required; vocab protocol
    must match when the profile specifies one.

    Args:
        run: Planned run spec.
        profile: Target condition profile.

    Returns:
        List of violation strings (empty = fully aligned).
    """
    v: list[str] = []
    if profile.datasets and run.dataset not in profile.datasets:
        v.append(f"dataset {run.dataset!r} not in profile {profile.id} datasets {list(profile.datasets)}")
    required_splits = profile.splits.get(run.dataset)
    if required_splits and run.split not in required_splits:
        v.append(f"split {run.split!r} not required by profile for {run.dataset}: {list(required_splits)}")
    if profile.base_models and run.base_model not in profile.base_models:
        v.append(f"base model {run.base_model!r} not accepted by profile {profile.id}: {list(profile.base_models)}")
    missing_metrics = [m for m in profile.metrics if m not in run.metrics]
    if missing_metrics:
        v.append(f"missing required metrics: {missing_metrics}")
    missing_modes = [d for d in profile.decoding_modes if d not in run.decoding_modes]
    if missing_modes:
        v.append(f"missing decoding modes to report: {missing_modes}")
    uncovered = [n for n in profile.distractor_sweep if n not in run.distractor_ns]
    if uncovered:
        v.append(f"distractor sweep missing N: {uncovered}")
    if run.seeds < profile.seeds_min:
        v.append(f"seeds {run.seeds} < profile minimum {profile.seeds_min}")
    if profile.anti_context_required and not run.anti_context:
        v.append("anti-context reporting required by profile but missing")
    if profile.vocab_protocol and run.vocab_protocol != profile.vocab_protocol:
        v.append(
            f"vocab protocol mismatch: run={run.vocab_protocol!r} profile={profile.vocab_protocol!r}"
        )
    return v


def check_against_all(run: RunSpec, profiles: dict[str, ConditionProfile]) -> dict[str, list[str]]:
    """Check a run against every loaded profile (multi-comparison view).

    Args:
        run: Planned run spec.
        profiles: ``load_profiles`` output.

    Returns:
        Mapping profile id -> violations (profiles with empty lists are
        fully aligned; the run may still target a subset for the main table).
    """
    return {pid: check_alignment(run, p) for pid, p in profiles.items()}


def pending_items(profiles: dict[str, ConditionProfile]) -> dict[str, list[str]]:
    """Collect all pending-verification items per profile (M1 checklist).

    Args:
        profiles: ``load_profiles`` output.

    Returns:
        Mapping profile id -> pending item strings.
    """
    return {pid: list(p.pending_verification) for pid, p in profiles.items() if p.pending_verification}