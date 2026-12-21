"""Ablation matrix, statistics, and runner (proposal §6.5).

Public surface re-exported for convenience; see each submodule for details.
"""

from prever_bias.ablations.matrix import (
    AblationLevel,
    AblationMatrix,
    AblationSpec,
    expand_runs,
    load_matrix,
    merge_overrides,
    sweep_spec,
)
from prever_bias.ablations.runner import config_hash, run_matrix
from prever_bias.ablations.stats import (
    holm_bonferroni,
    mcnemar_pvalue,
    mean_std,
    paired_bootstrap_ci,
)

__all__ = [
    "AblationLevel",
    "AblationMatrix",
    "AblationSpec",
    "expand_runs",
    "load_matrix",
    "merge_overrides",
    "sweep_spec",
    "config_hash",
    "run_matrix",
    "holm_bonferroni",
    "mcnemar_pvalue",
    "mean_std",
    "paired_bootstrap_ci",
]