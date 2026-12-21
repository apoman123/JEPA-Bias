"""Ablation matrix CLI (proposal §6.5).

Modes:
    --dry-run   Expand the matrix and print the run plan (no execution).
    --demo      Run a mini synthetic matrix (A7 K-sweep {2,4} x 2 seeds)
                through the real tiny Gate-0 pipeline — proves matrix loading,
                override merging, per-run training/scoring and aggregation work
                end to end. CPU-only, deterministic, no downloads.
    --real      Not implemented until M1 (needs real corpora/TTS/GPU).

Examples:
    uv run python scripts/run_ablations.py --dry-run
    uv run python scripts/run_ablations.py --demo --output outputs/ablations_demo.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from prever_bias.ablations.matrix import expand_runs, load_matrix  # noqa: E402


def _load_run_smoke():
    """Import scripts/run_smoke.py as a module (scripts is not a package).

    Returns:
        The loaded run_smoke module object.
    """
    path = REPO_ROOT / "scripts" / "run_smoke.py"
    spec = importlib.util.spec_from_file_location("run_smoke_mod", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_output(output_path: str) -> Path:
    """Resolve an output path relative to the repo root.

    Args:
        output_path: Absolute or repo-relative path.

    Returns:
        Resolved Path.
    """
    out = Path(output_path)
    return out if out.is_absolute() else REPO_ROOT / out


def run_demo(output_path: str | None) -> int:
    """Execute the Gate-0 demo matrix through the tiny synthetic pipeline.

    Args:
        output_path: Optional JSON path for the ledger.

    Returns:
        Process exit code (0 = ok).
    """
    import torch
    import yaml

    from prever_bias.audio.frontend import LogMelFrontend

    smoke = _load_run_smoke()
    with open(REPO_ROOT / "configs" / "smoke.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    corpus = smoke.build_corpus(cfg)
    frontend = LogMelFrontend(
        sample_rate=int(cfg["frontend"]["sample_rate"]),
        n_fft=int(cfg["frontend"]["n_fft"]),
        hop=int(cfg["frontend"]["hop"]),
        n_mels=int(cfg["frontend"]["n_mels"]),
    )
    batches = smoke.build_smoke_batches(cfg, corpus, frontend)
    gmm = smoke.make_gmm(
        [b["mel"] for b in batches], int(cfg["gmm"]["n_clusters"]), int(cfg["gmm"]["seed"])
    )

    ledger = smoke.ablations_plumbing(cfg, corpus, frontend, batches, gmm)
    if output_path:
        out = _resolve_output(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(ledger, f, indent=2, ensure_ascii=False)
    print(f"[ablations-demo] runs={ledger['n_runs']} source={ledger['matrix_source']}")
    for spec_name, levels in ledger["aggregate"].items():
        for level_id, agg in levels.items():
            metrics = {k: v["mean"] for k, v in agg["metrics"].items() if v}
            print(f"[ablations-demo] {spec_name}/{level_id}: {metrics}")
    if output_path:
        print(f"[ablations-demo] ledger: {out}")
    return 0


def _print_plan(matrix, runs) -> None:
    """Print the expanded run plan grouped by spec.

    Args:
        matrix: Loaded ablation matrix.
        runs: Expanded run dicts.
    """
    by_family: dict[str, int] = {}
    for r in runs:
        by_family[r["family"]] = by_family.get(r["family"], 0) + 1
    print(f"[ablations] specs={len(matrix.specs)} runs={len(runs)} by_family={by_family}")
    current = None
    for r in runs:
        if r["spec"] != current:
            current = r["spec"]
            spec = next(s for s in matrix.specs if s.name == current)
            print(f"\n  {current} [{spec.family}] {spec.description}")
        print(f"    - {r['run_id']}  reference={r['reference']}  overrides={r['overrides']}")


def main() -> int:
    """Parse args and dispatch to dry-run / demo / real modes.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "ablations.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="print the run plan, no execution")
    parser.add_argument("--demo", action="store_true", help="run the synthetic mini matrix")
    parser.add_argument("--real", action="store_true", help="run the real pipeline (M1+, not implemented)")
    parser.add_argument("--output", default=None, help="ledger JSON path (demo mode)")
    args = parser.parse_args()

    if args.real:
        print(
            "[ablations] --real is not implemented until M1: it needs real corpora "
            "(LibriSpeech/AISHELL), real TTS/G2P backends and GPU training. "
            "See docs/roadmap.md. Use --dry-run to inspect the plan, --demo for the "
            "synthetic plumbing check.",
            file=sys.stderr,
        )
        return 2

    if args.demo:
        return run_demo(args.output)

    matrix = load_matrix(args.config)
    runs = expand_runs(matrix)
    if args.dry_run:
        _print_plan(matrix, runs)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())