"""Ablation runner: matrix expansion, pipeline injection, aggregation.

``run_matrix`` expands the matrix into runs, calls an injected ``pipeline_fn``
per run (so the same matrix drives the synthetic demo today and the real M1+
pipeline later), then aggregates per (spec, level): mean/std across seeds and
paired-bootstrap CIs against the spec's reference level. Every run is stamped
with a canonical config hash for the reproducibility ledger (§6.5.4).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Callable, Optional

from prever_bias.ablations.matrix import AblationMatrix, expand_runs
from prever_bias.ablations.stats import mean_std, paired_bootstrap_ci


def config_hash(config: dict) -> str:
    """Canonical SHA-256 hash of a config dict (reproducibility ledger).

    Args:
        config: Nested config dict.

    Returns:
        Hex digest of the canonical JSON encoding (sorted keys).
    """
    blob = json.dumps(config, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_matrix(
    matrix: AblationMatrix,
    pipeline_fn: Callable[[dict], dict],
    output_path: Optional[str] = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Execute an ablation matrix and aggregate the results.

    Args:
        matrix: Loaded ablation matrix.
        pipeline_fn: Callable run-dict -> {"metrics": {name: float},
            optional "paired_diffs": [float] per-occurrence diffs vs the
            spec's reference level}.
        output_path: Optional JSON path for the full ledger.
        n_boot: Bootstrap resamples for CIs.
        seed: RNG seed for bootstrap resampling.

    Returns:
        Ledger dict: {matrix_source, generated_at, n_runs, n_boot, runs,
        aggregate}. Aggregate maps spec -> level -> {n_seeds, metrics,
        paired_ci_vs_reference}.
    """
    runs = expand_runs(matrix)
    records = []
    diffs_by_level: dict[tuple[str, str], list[float]] = {}
    for run in runs:
        out = pipeline_fn(run)
        metrics = {str(k): float(v) for k, v in (out.get("metrics") or {}).items()}
        records.append(
            {
                "run_id": run["run_id"],
                "spec": run["spec"],
                "family": run["family"],
                "level": run["level"],
                "seed": run["seed"],
                "reference": run["reference"],
                "config_hash": config_hash(run["config"]),
                "metrics": metrics,
            }
        )
        paired = out.get("paired_diffs")
        if paired is not None and not run["reference"]:
            diffs_by_level.setdefault((run["spec"], run["level"]), []).extend(
                float(x) for x in paired
            )

    aggregate: dict[str, dict] = {}
    for spec in matrix.specs:
        spec_records = [r for r in records if r["spec"] == spec.name]
        metric_names = sorted({k for r in spec_records for k in r["metrics"]})
        ref_level = spec.levels[0].id
        agg_spec: dict[str, dict] = {}
        for level in spec.levels:
            recs = [r for r in spec_records if r["level"] == level.id]
            level_agg: dict = {"n_seeds": len(recs), "metrics": {}, "paired_ci_vs_reference": None}
            for name in metric_names:
                vals = [r["metrics"][name] for r in recs if name in r["metrics"]]
                level_agg["metrics"][name] = (
                    {"mean": round(mean_std(vals)[0], 6), "std": round(mean_std(vals)[1], 6)}
                    if vals
                    else None
                )
            diffs = diffs_by_level.get((spec.name, level.id))
            if diffs and level.id != ref_level:
                lo, hi, point = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
                level_agg["paired_ci_vs_reference"] = {"lo": lo, "hi": hi, "point": point}
            agg_spec[level.id] = level_agg
        aggregate[spec.name] = agg_spec

    ledger = {
        "matrix_source": matrix.source,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_runs": len(records),
        "n_boot": n_boot,
        "runs": records,
        "aggregate": aggregate,
    }
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(ledger, f, indent=2, ensure_ascii=False)
    return ledger