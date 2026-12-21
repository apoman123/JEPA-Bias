"""System test: the one-command smoke script (Gate 0 mechanics, proposal §12.0).

Runs ``scripts/run_smoke.py`` as a subprocess in a clean interpreter and
validates the exit code and the JSON report contract.
"""

import json
import subprocess
import sys

REQUIRED_KEYS = (
    "meta", "data", "training", "gmm", "verifier_metrics", "gate",
    "fusion_demo", "harness_plumbing", "ablations_plumbing", "checks", "status",
)


def test_run_smoke_script(repo_root):
    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_smoke.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, (
        f"smoke script failed (exit {result.returncode}):\n"
        f"STDOUT tail:\n{result.stdout[-2000:]}\nSTDERR tail:\n{result.stderr[-2000:]}"
    )

    report_path = repo_root / "outputs" / "smoke_report.json"
    assert report_path.exists(), "smoke report was not written"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["status"] == "PASS", f"report status FAIL: {report.get('checks')}"
    for key in REQUIRED_KEYS:
        assert key in report, f"missing report section: {key}"
    assert all(report["checks"].values()), f"failed checks: {report['checks']}"

    # sanity on reported values
    assert report["data"]["n_hotwords"] > 0
    assert report["data"]["n_val_pos"] > 0 and report["data"]["n_val_neg"] > 0
    assert len(report["training"]["loss_curve"]) > 0
    assert report["fusion_demo"]["ok"] is True
    assert 0.0 <= report["gate"]["threshold"] <= 1.0
    assert report["meta"]["elapsed_s"] >= 0
    # ablation runner plumbing: 2 levels x 2 seeds, aggregated metrics finite
    abl = report["ablations_plumbing"]
    assert abl["n_runs"] == 4
    agg = abl["aggregate"]["A7_control_windows"]
    assert set(agg) == {"k2", "k4"}
    for level in agg.values():
        assert level["n_seeds"] == 2
        for metric in level["metrics"].values():
            assert metric is not None and metric["mean"] == metric["mean"]  # not NaN