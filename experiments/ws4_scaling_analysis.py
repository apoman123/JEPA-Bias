"""WS4 scaling-law analysis: Mode A disc-head gate vs encoder-pretrain scale.

Aggregates the WS4 gate ladder (``outputs/experiments/ws4_gate_<scale>_s<seed>``
runs produced by ``scripts/ws4_gate_ladder.sh`` -> ``train_verifier_exp.py
--disc-head``) into per-run and per-scale tables plus scaling-curve PNGs:

- disc-head AUC present-vs-absent / present-vs-rest / present-vs-nearmiss
  (the calibrated-gate precision/false-accept proxies at gate level; the
  present-vs-ABSENT subset is the primary false-accept framing -- near-miss
  decoys are the RC1-hard case and are kept as separate context metrics),
- FPR@95%TPR of the raw disc logit (p-v-a primary, full-set context),
- isotonic/Platt calibration of the disc logit (half-split protocol identical
  to ``train_verifier_exp.calibrate_and_report``): ECE on the eval half +
  target-FPR gate operating points (alpha in {0.005, 0.01, 0.02}),
- reference series: the v1.5 Mode-B learning-curve ``s``-score AUCs
  (``verifier_9h_s*`` / ``verifier_116h_s*``) and the random-init disc-head
  reference (``verifier_p1_improved``).

Outputs land under ``outputs/experiments/ws4_scaling/`` (CSV + PNG). The
script is idempotent and tolerant of partially finished ladders (only scales
with at least one completed run are plotted).

Usage:
    python experiments/ws4_scaling_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import OUT_DIR, log

from prever_bias.eval.verifier_eval import ece, fpr_at_tpr, roc_auc
from prever_bias.models.calibrator import (
    CalibratedGate,
    GateConfig,
    IsotonicCalibrator,
    PlattCalibrator,
)

ALPHAS = (0.005, 0.01, 0.02)
SEEDS = (20261221, 20261222, 20261223)

# scale tag -> (run-dir prefix, encoder-pretrain pool dir under DATA_DIR,
# nominal label for the x axis, splits the encoder pretraining actually used)
SCALES = {
    "9h": ("ws4_gate_9h", "segments", 9.75, ("train",)),
    "116h": ("ws4_gate_116h", "segments_116h", 116.0, ("train", "dev")),
    "960h": ("ws4_gate_960h", "segments_960h", 960.0, ("train", "dev")),
}
REF_DIRS = {  # v1.5 Mode-B learning-curve runs (s-score reference series)
    "9h": [f"verifier_9h_s{s}" for s in (0, 1, 2)],
    "116h": ["verifier_116h", "verifier_116h_s1", "verifier_116h_s2"],
}
RAND_INIT_REF = "verifier_p1_improved"  # disc head on a random encoder (0.744)
OUT_SUBDIR = OUT_DIR / "ws4_scaling"


def pool_hours(segments_dir: str, splits: tuple[str, ...]) -> float:
    """Measure the encoder-pretraining audio pool hours for the used splits.

    Args:
        segments_dir: Segment pool dir name under ``common.DATA_DIR``.
        splits: Split names the encoder pretraining actually consumed.

    Returns:
        Pool hours as (last offset) / 16000 / 3600 summed over ``splits``.
    """
    total = 0.0
    for split in splits:
        p = common.DATA_DIR / segments_dir / f"{split}.npz"
        if not p.exists():
            continue
        try:
            blob = np.load(p)
            off = blob["offsets"]
            total += float(off[-1]) / 16000.0 / 3600.0
        except Exception:  # pragma: no cover - defensive on partial builds
            log(f"pool_hours: cannot read {p}")
    return round(total, 2)


def pool_crops_hours(segments_dir: str, splits: tuple[str, ...]) -> float:
    """Measure the usable 4 s-crop hours (what pretraining actually draws).

    4 s crops discard per-utterance remainders, so the crop volume is below
    the pool span (e.g. 9.75h-crop point: 11.67h pool). The waveform end
    comes from the npy header only (never loads the array -- the 960h
    train.npz is 202.8 GiB).

    Args:
        segments_dir: Segment pool dir name under ``common.DATA_DIR``.
        splits: Split names the encoder pretraining actually consumed.

    Returns:
        Crop hours: sum(floor(seg_len / 64000)) * 4 s / 3600 over splits.
    """
    import zipfile

    crop_samples = 4 * 16000
    total = 0.0
    for split in splits:
        p = common.DATA_DIR / segments_dir / f"{split}.npz"
        if not p.exists():
            continue
        try:
            with zipfile.ZipFile(p) as zf:
                with zf.open("waveforms.npy") as f:
                    version = np.lib.format.read_magic(f)
                    fn = {
                        (1, 0): np.lib.format.read_array_header_1_0,
                        (2, 0): np.lib.format.read_array_header_2_0,
                    }[version]
                    shape, _fortran, _dtype = fn(f)
                end = int(np.prod(shape))
            blob = np.load(p)
            off = blob["offsets"].astype(np.int64)
            lens = np.diff(off)
            if len(off) >= 2:
                lens = np.append(lens, end - int(off[-2]))
            total += float((lens // crop_samples).sum()) * 4.0 / 3600.0
        except Exception:  # pragma: no cover - defensive on partial builds
            log(f"pool_crops_hours: cannot read {p}")
    return round(total, 2)


def _auc_subset(scores: np.ndarray, class_ids: np.ndarray, keep: tuple[str, ...]) -> float:
    """AUC of ``scores`` restricted to ``keep`` classes (present=1, rest=0).

    Args:
        scores: Per-item score array.
        class_ids: Per-item class labels (``present``/``absent``/``nearmiss``).
        keep: Classes to include in the binary cut.

    Returns:
        ROC AUC, or ``nan`` when the subset is degenerate.
    """
    m = np.isin(class_ids, list(keep))
    if m.sum() < 10:
        return float("nan")
    labels = (class_ids[m] == "present").astype(int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(roc_auc(scores[m], labels))


def _calibrate(scores: np.ndarray, labels: np.ndarray, prefix: str = "") -> dict:
    """Half-split isotonic/Platt calibration of one score (gate protocol).

    Mirrors ``train_verifier_exp.calibrate_and_report`` (rng seed 7 shuffle,
    fit on the first half, report ECE + target-FPR operating points on the
    second half) so calibration numbers are comparable across scales.

    Args:
        scores: Raw scores (all items of the subset).
        labels: Binary labels (present=1).
        prefix: Key suffix distinguishing subsets (``pva``/``full``).

    Returns:
        Dict with ``ece_<name>_<prefix>`` and per-alpha gate behaviour
        (threshold, achieved FPR, TPR) for both calibrators.
    """
    n = len(scores)
    idx = np.arange(n)
    rng = np.random.default_rng(7)
    rng.shuffle(idx)
    half = n // 2
    ci, ei = idx[:half], idx[half:]
    out: dict = {}
    for name, mk in (("isotonic", IsotonicCalibrator), ("platt", PlattCalibrator)):
        gate0 = CalibratedGate(mk(), GateConfig(target_fpr=0.01, min_val_occurrences=0))
        gate0.fit(scores[ci], labels[ci])
        p_eval = gate0.predict_proba(scores[ei])
        out[f"ece_{name}_{prefix}"] = round(float(ece(p_eval, labels[ei])), 4)
        per_alpha = {}
        for a in ALPHAS:
            gate = CalibratedGate(mk(), GateConfig(target_fpr=float(a), min_val_occurrences=0))
            gate.fit(scores[ci], labels[ci])
            p = gate.predict_proba(scores[ei])
            neg, pos = labels[ei] == 0, labels[ei] == 1
            per_alpha[str(a)] = {
                "threshold": round(float(gate.threshold), 6),
                "achieved_fpr": round(float(np.mean(p[neg] >= gate.threshold)), 4),
                "tpr": round(float(np.mean(p[pos] >= gate.threshold)), 4),
            }
        out[f"gate_{name}_{prefix}"] = per_alpha
    return out


def run_metrics(run_dir: Path) -> dict:
    """Compute the WS4 metric set for one gate-ladder run.

    Primary precision/false-accept framing = the present-vs-ABSENT subset
    (true negatives; near-miss decoys are the RC1-hard case and are kept as
    separate context metrics, not mixed into the false-accept rates).

    Args:
        run_dir: Run output dir containing ``gate2_results.json`` and
            ``gate2_scores.npz``.

    Returns:
        Flat dict of per-run metrics (AUCs, FPR@95TPR, calibration).
    """
    import json

    res = json.loads((run_dir / "gate2_results.json").read_text())
    z = np.load(run_dir / "gate2_scores.npz")
    labels = z["labels"]
    class_ids = np.asarray(z["class_ids"])
    disc = z["disc_logit"] if "disc_logit" in z else None
    s = z["s"]
    car = z["car"] if "car" in z else None
    out: dict = {
        "auc_s_pvr": round(_auc_subset(s, class_ids, ("present", "absent", "nearmiss")), 4),
        "auc_s_pvn": round(_auc_subset(s, class_ids, ("present", "nearmiss")), 4),
    }
    if car is not None:
        out["auc_car_pvr"] = round(_auc_subset(car, class_ids, ("present", "absent", "nearmiss")), 4)
    if disc is not None:
        # full-set context (near-miss negatives mixed in -> RC1 contamination)
        out["auc_disc_pvr"] = round(_auc_subset(disc, class_ids, ("present", "absent", "nearmiss")), 4)
        out["auc_disc_pvn"] = round(_auc_subset(disc, class_ids, ("present", "nearmiss")), 4)
        out["fpr95_disc_full"] = round(float(fpr_at_tpr(disc, labels, 0.95)), 4)
        out.update(_calibrate(disc, labels, prefix="full"))
        # primary: present-vs-absent subset (true-negative false-accept framing)
        m_pva = np.isin(class_ids, ["present", "absent"])
        disc_pva, labels_pva = disc[m_pva], labels[m_pva]
        out["auc_disc_pva"] = round(float(roc_auc(disc_pva, labels_pva)), 4)
        out["fpr95_disc_pva"] = round(float(fpr_at_tpr(disc_pva, labels_pva, 0.95)), 4)
        out.update(_calibrate(disc_pva, labels_pva, prefix="pva"))
        g = out.get("gate_isotonic_pva", {}).get("0.01", {})
        out["gate_iso_pva_a01_fpr"] = g.get("achieved_fpr")
        out["gate_iso_pva_a01_tpr"] = g.get("tpr")
    out["seed"] = res.get("meta", {}).get("seed")
    out["train_seconds"] = None
    hist_p = run_dir / "history.json"
    if hist_p.exists():
        import json as _json

        h = _json.loads(hist_p.read_text())
        out["train_seconds"] = h.get("train_seconds")
    return out


def collect() -> list[dict]:
    """Gather per-run metrics for every completed WS4 ladder run.

    Returns:
        List of row dicts (scale, run, seed + metrics), sorted by scale/seed.
    """
    rows: list[dict] = []
    for scale, (prefix, _seg, _nom, _sp) in SCALES.items():
        for seed in SEEDS:
            d = OUT_DIR / f"{prefix}_s{seed}"
            if not (d / "gate2_results.json").exists():
                continue
            r = run_metrics(d)
            r.update({"scale": scale, "run": d.name, "seed": seed})
            rows.append(r)
            log(f"collected {d.name}: disc pva={r.get('auc_disc_pva')}")
    return rows


def reference_rows() -> dict:
    """Collect reference series (Mode-B s AUCs, random-init disc references).

    Returns:
        Dict with ``modeb_s`` (per-scale s AUC lists), ``rand_init_disc``
        (present-vs-absent/rest/nearmiss AUCs of the disc head on a RANDOM
        encoder -- ``verifier_p1_improved``, the 0.744 reference run) when
        that run exists.
    """
    ref: dict = {"modeb_s": {}, "rand_init_disc": {}}
    for scale, dirs in REF_DIRS.items():
        vals = []
        for name in dirs:
            d = OUT_DIR / name
            if not (d / "gate2_scores.npz").exists():
                continue
            z = np.load(d / "gate2_scores.npz")
            cid = np.asarray(z["class_ids"])
            vals.append(_auc_subset(z["s"], cid, ("present", "absent", "nearmiss")))
        ref["modeb_s"][scale] = vals
    d = OUT_DIR / RAND_INIT_REF
    if (d / "gate2_scores.npz").exists():
        z = np.load(d / "gate2_scores.npz")
        cid = np.asarray(z["class_ids"])
        if "disc_logit" in z:
            ref["rand_init_disc"]["pva"] = round(
                _auc_subset(z["disc_logit"], cid, ("present", "absent")), 4
            )
            ref["rand_init_disc"]["pvr"] = round(
                _auc_subset(z["disc_logit"], cid, ("present", "absent", "nearmiss")), 4
            )
            ref["rand_init_disc"]["pvn"] = round(
                _auc_subset(z["disc_logit"], cid, ("present", "nearmiss")), 4
            )
    return ref


def write_tables(rows: list[dict], ref: dict, hours: dict[str, float],
                 crops: dict[str, float]) -> tuple[Path, Path]:
    """Write per-run + per-scale summary CSVs under ``OUT_SUBDIR``.

    Args:
        rows: Per-run metric rows from :func:`collect`.
        ref: Reference series dict from :func:`reference_rows`.
        hours: Measured pool span hours per scale tag.
        crops: Measured usable 4 s-crop hours per scale tag.

    Returns:
        Tuple (runs_csv_path, summary_csv_path).
    """
    import csv

    OUT_SUBDIR.mkdir(parents=True, exist_ok=True)
    runs_csv = OUT_SUBDIR / "ws4_gate_scaling_runs.csv"
    summ_csv = OUT_SUBDIR / "ws4_gate_scaling_summary.csv"
    cols = [
        "scale", "run", "seed", "pool_hours", "pool_crops_hours",
        "auc_disc_pva", "auc_disc_pvr", "auc_disc_pvn",
        "fpr95_disc_pva", "fpr95_disc_full",
        "ece_isotonic_pva", "ece_platt_pva", "ece_isotonic_full", "ece_platt_full",
        "gate_iso_pva_a01_fpr", "gate_iso_pva_a01_tpr",
        "auc_s_pvr", "auc_s_pvn", "auc_car_pvr", "train_seconds",
    ]
    with runs_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["scale"], x["seed"] or 0)):
            r2 = dict(r)
            r2["pool_hours"] = hours.get(r["scale"])
            r2["pool_crops_hours"] = crops.get(r["scale"])
            w.writerow(r2)

    metric_cols = [c for c in cols if c not in ("scale", "run", "seed", "pool_hours",
                                                "pool_crops_hours", "train_seconds")]
    with summ_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scale", "pool_hours", "pool_crops_hours", "n_seeds"]
                   + [f"{c}_mean" for c in metric_cols]
                   + [f"{c}_std" for c in metric_cols])
        for scale in SCALES:
            sub = [r for r in rows if r["scale"] == scale]
            if not sub:
                continue
            w.writerow([scale, hours.get(scale), crops.get(scale), len(sub)]
                       + [f"{np.nanmean([r.get(c) for r in sub]):.4f}" for c in metric_cols]
                       + [f"{np.nanstd([r.get(c) for r in sub]):.4f}" for c in metric_cols])
    log(f"tables -> {runs_csv} , {summ_csv}")
    return runs_csv, summ_csv


def plot_curves(rows: list[dict], ref: dict, hours: dict[str, float],
                crops: dict[str, float]) -> Path:
    """Render the WS4 scaling curves (precision/false-accept vs data scale).

    Args:
        rows: Per-run metric rows from :func:`collect`.
        ref: Reference series dict from :func:`reference_rows`.
        hours: Measured pool span hours per scale tag.
        crops: Measured usable 4 s-crop hours per scale tag.

    Returns:
        Path of the saved PNG (``scaling_curves.png``).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_SUBDIR.mkdir(parents=True, exist_ok=True)
    png = OUT_SUBDIR / "scaling_curves.png"
    # x positions = the ladder's nominal scale labels (9.75/116/960 h);
    # measured pool span + crop volumes go in the footnote/CSV.
    x_of = {s: np.log10(nom) for s, (_p, _d, nom, _sp) in SCALES.items()}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        "WS4 scaling: Mode A disc-head gate vs encoder-pretraining data scale\n"
        "(SAME gate protocol: train_verifier_exp --disc-head 4000 steps, 3 seeds; "
        "x = log10 pretraining hours)",
        fontsize=11,
    )

    def series(scale_list: list[str], key: str) -> tuple[list[float], list[float], list[float]]:
        xs, ms, ss = [], [], []
        for sc in scale_list:
            sub = [r[key] for r in rows if r["scale"] == sc and r.get(key) is not None]
            if not sub:
                continue
            xs.append(x_of[sc])
            ms.append(float(np.nanmean(sub)))
            ss.append(float(np.nanstd(sub)))
        return xs, ms, ss

    scale_order = [s for s in SCALES if any(r["scale"] == s for r in rows)]

    # Panel 1: disc-head AUC present-vs-absent (+ present-vs-rest)
    ax = axes[0][0]
    for key, lbl, mk in (
        ("auc_disc_pva", "present-vs-absent", "o"),
        ("auc_disc_pvr", "present-vs-rest", "s"),
    ):
        xs, ms, ss = series(scale_order, key)
        ax.errorbar(xs, ms, yerr=ss, marker=mk, label=lbl, capsize=3)
        for xi, mi in zip(xs, ms):
            ax.annotate(f"{mi:.3f}", (xi, mi), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8)
    rid = ref.get("rand_init_disc", {})
    if rid.get("pvr") is not None:
        ax.axhline(rid["pvr"], ls="--", c="gray",
                   label=f"random-init ref p-v-r ({rid['pvr']})")
    if rid.get("pva") is not None:
        ax.axhline(rid["pva"], ls=":", c="gray",
                   label=f"random-init ref p-v-a ({rid['pva']})")
    ax.set_ylabel("disc-head ROC AUC")
    ax.set_title("Gate discrimination (precision proxy)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 2: disc-head AUC present-vs-nearmiss (RC1 boundary)
    ax = axes[0][1]
    xs, ms, ss = series(scale_order, "auc_disc_pvn")
    ax.errorbar(xs, ms, yerr=ss, marker="^", label="disc present-vs-nearmiss", capsize=3)
    xs, ms, ss = series(scale_order, "auc_s_pvn")
    ax.errorbar(xs, ms, yerr=ss, marker="v", ls="--", label="Mode B s present-vs-nearmiss", capsize=3)
    ax.axhline(0.5, ls=":", c="gray")
    if rid.get("pvn") is not None:
        ax.axhline(rid["pvn"], ls="--", c="gray",
                   label=f"random-init ref ({rid['pvn']})")
    ax.set_ylim(0.4, 0.75)
    ax.set_ylabel("AUC")
    ax.set_title("Near-miss cut (RC1 boundary: chance = 0.5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 3: calibration ECE (isotonic / platt) on the disc logit, p-v-a subset
    ax = axes[1][0]
    for key, lbl in (("ece_isotonic_pva", "isotonic"), ("ece_platt_pva", "platt")):
        xs, ms, ss = series(scale_order, key)
        ax.errorbar(xs, ms, yerr=ss, marker="o", label=lbl, capsize=3)
    ax.axhline(0.05, ls="--", c="green", label="ECE<0.05 criterion")
    ax.set_ylabel("ECE (disc logit, half-split)")
    ax.set_title("Calibration quality (P(present), p-v-a subset)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 4: FPR@95%TPR (raw disc logit, p-v-a) + calibrated gate @ alpha=0.01
    ax = axes[1][1]
    xs, ms, ss = series(scale_order, "fpr95_disc_pva")
    ax.errorbar(xs, ms, yerr=ss, marker="o", label="FPR@95%TPR (raw logit, p-v-a)", capsize=3)
    xs, ms, ss = series(scale_order, "gate_iso_pva_a01_fpr")
    ax.errorbar(xs, ms, yerr=ss, marker="D", ls="--", label="calibrated gate FPR @ target 0.01", capsize=3)
    xs, ms, ss = series(scale_order, "gate_iso_pva_a01_tpr")
    ax.errorbar(xs, ms, yerr=ss, marker="x", ls=":", label="calibrated gate TPR @ target 0.01", capsize=3)
    ax.set_ylabel("rate")
    ax.set_title("False-accept control (p-v-a, target-FPR gate)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("encoder-pretraining data scale (nominal hours, log10)")
        ticks = list(SCALES.keys())
        ax.set_xticks([x_of[t] for t in ticks])
        ax.set_xticklabels([f"{SCALES[t][2]:g}h" for t in ticks], fontsize=8)

    # footnotes: measured pool/crop volumes + v1.5 Mode-B reference curve
    meas = "measured pool span / usable 4s-crop hours: " + "  ".join(
        f"{sc}: {hours.get(sc, float('nan')):.1f}h / {crops.get(sc, float('nan')):.1f}h"
        for sc in scale_order
    )
    foot = "v1.5 Mode-B learning curve (s AUC p-v-rest): "
    for sc in scale_order:
        v = ref.get("modeb_s", {}).get(sc)
        if v:
            foot += f"{sc}: {np.nanmean(v):.3f}  "
    fig.text(0.01, 0.032, meas, fontsize=8, color="gray")
    fig.text(0.01, 0.012, foot, fontsize=8, color="gray")

    fig.tight_layout(rect=(0, 0.055, 1, 0.96))
    fig.savefig(png, dpi=150)
    log(f"curves -> {png}")
    return png


def main() -> int:
    """Run the WS4 aggregation: tables + scaling-curve PNG.

    Returns:
        Exit code (0 ok).
    """
    rows = collect()
    if not rows:
        log("no WS4 gate runs found yet -- nothing to aggregate")
        return 1
    hours = {s: pool_hours(seg, sp) for s, (_p, seg, _n, sp) in SCALES.items()}
    crops = {s: pool_crops_hours(seg, sp) for s, (_p, seg, _n, sp) in SCALES.items()}
    log(f"pool hours (span): {hours}")
    log(f"pool hours (4s crops): {crops}")
    ref = reference_rows()
    write_tables(rows, ref, hours, crops)
    plot_curves(rows, ref, hours, crops)
    # console summary
    for scale in SCALES:
        sub = [r for r in rows if r["scale"] == scale]
        if not sub:
            continue
        pva = [r.get("auc_disc_pva") for r in sub]
        pvr = [r.get("auc_disc_pvr") for r in sub]
        pvn = [r.get("auc_disc_pvn") for r in sub]
        ece = [r.get("ece_isotonic_pva") for r in sub]
        gtpr = [r.get("gate_iso_pva_a01_tpr") for r in sub]
        log(
            f"{scale} (n={len(sub)}): disc pva={np.nanmean(pva):.4f}±{np.nanstd(pva):.4f} "
            f"pvr={np.nanmean(pvr):.4f}±{np.nanstd(pvr):.4f} "
            f"pvn={np.nanmean(pvn):.4f}±{np.nanstd(pvn):.4f} "
            f"ece_iso_pva={np.nanmean(ece):.4f} gateTPR@1%FPR={np.nanmean(gtpr):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())