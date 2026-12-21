"""Benchmark and SOTA baseline registry (proposal §6.6).

Code is the source of truth: ``docs/benchmarks.md`` and proposal §6.6 are
snapshots of this module. Tiers: 1 = rerun (public code), 2 = reimplement
(open paper, sufficient spec), 3 = cite-only (closed/pending verification).
"""

from prever_bias.benchmarks.registry import (
    BASELINES,
    DATASETS,
    BaselineSpec,
    DatasetSpec,
    comparison_plan,
    tier_summary,
    to_markdown_table,
    validate_registry,
)

__all__ = [
    "BASELINES",
    "DATASETS",
    "BaselineSpec",
    "DatasetSpec",
    "comparison_plan",
    "tier_summary",
    "to_markdown_table",
    "validate_registry",
]