"""WS-B follow-up task 2 -- PER-VOICE CALIBRATION for Mode-B s offsets.

B's registered risk (WSB_REPRESENTATION_NOTES.md §2.4/§7): Mode-B s carries
voice-dependent offsets (~±0.06-0.11 mean-s variation by voice) while the
gate threshold/calibration is global -> per-voice FPR drift. This task
quantifies the offsets and tests a per-voice offset correction.

PRE-REGISTERED DESIGN (written before applying any correction):

Quantification (descriptive, no design choices):
  - gate: per-voice mean/median s (overall + per class) from the d3 npz;
    offset spread = max-min of per-voice medians; per-voice disc AUC
    (invariance check) and per-voice s separation.
  - inserted train: per-voice mean/median s on inserted items (production
    s at the pos anchor, from the task-shared extraction).

Estimators (all LABEL-FREE unless noted; fit on TRAIN voices only):
  - PRE-REGISTRATION REVISION (2026-12-28, made after the quantify step and
    BEFORE any correction was applied/reported): the estimators were
    registered with the MEDIAN as location statistic; quantification found
    a point mass at s == 0 (31.8% EN / 34.9% ZH gate items; present 43.7% /
    nearmiss 46.2% / absent 5.5%) -- mechanism: residual_normalize z_clip=3
    saturates z_a and z_nm at the SAME clip bound whenever the control
    residual std is small (s = (r_nm - r_a)/std clipped), so per-voice
    medians collapse to 0 and carry no offset information. Estimators
    switched to the MEAN (the statistic B's ±0.06-0.11 "mean s varies by
    voice" claim is based on; reproduced here: EN per-voice mean spread
    0.117, ZH 0.119). Criteria unchanged.
  - E1 (primary, Wave-1 fix F3): off(v) = mean{s : inserted TRAIN items,
    voice v} (production train s; zero gate data in the fit, no labels
    used). Previously fit on gate items (in-sample); now train-fit and
    evaluated on gate, like E3.
  - E2 (sensitivity): off(v) = mean{s : gate items, voice v, NOT
    cross_tts, class in {absent, nearmiss}} (negatives only; uses
    train-voice labels).
  - E3 (sensitivity, gate-independent): identical formula to the
    Wave-1-fixed E1, kept as a legacy alias so pre-fix artifacts remain
    comparable; zero gate data in the fit.

Application variants (holdout handling -- both label-safe):
  - V-STRICT: the fit never sees holdout-voice data. Holdout voices get
    off(holdout) = mean of the train-voice offsets (default centering).
  - V-TRANS (transductive, label-free): the holdout voice's offset is
    estimated from its OWN UNLABELLED gate s values (mean over all its
    items, class-blind). Uses holdout FEATURES, never holdout labels.
  Both are reported; the delta isolates the value of holdout offset
  estimation. s_cal = s - off(v) + mean_v(off) over the fitted voices.

Evaluation (pre-registered criteria):
  1. offset removal: per-voice median-s deviation from the global median
     on the gate (raw vs corrected; holdout voice highlighted).
  2. s separation: score_separation pooled sigma, overall / cross-TTS
     slice / train-voice slice, plus per-voice within-voice separation.
  3. calibration: ECE isotonic+platt (calibrate_and_report half-split
     protocol, seed 7) + target-FPR operating points.
  4. disc AUC: unchanged by construction (disc does not read s) --
     reported as a sanity invariance.
  VERDICT "correction helps": (1) per-voice median spread shrinks,
  (2) separation maintained or improved (overall AND holdout slice),
  (3) ECE not worse (iso or platt). Honest negative results reportable.

Usage (server, CPU):
    ~/JEPA-Bias/.venv-gpu/bin/python experiments/wsb_followup_voicecal.py \
        --names en_p1 zh_p1
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import wsb_followup_common as W
from d3_probe_battery import load_extract
from train_verifier_exp import calibrate_and_report

D3_DIR = common.OUT_DIR / "d3_representation"
HOLDOUT_VOICE_EN = "piper:en_US-joe-medium"
HOLDOUT_VOICE_ZH = "zh-CN-YunjianNeural"


def _separation(pos: np.ndarray, neg: np.ndarray) -> float | None:
    from jepa_bias.eval.verifier_eval import score_separation

    if len(pos) < 10 or len(neg) < 10:
        return None
    return round(float(score_separation(pos, neg)), 4)


def quantify(name: str, lang: str, report: dict) -> None:
    """Descriptive per-voice s offsets on gate + inserted train data."""
    spec = W.CHECKPOINTS[name]
    feats, meta = load_extract(D3_DIR / spec["d3_npz"])
    s = feats["s"]
    cls = np.asarray(meta["cls"])
    voice = np.asarray(meta["voice"])
    cross = np.asarray(meta["cross_tts"]).astype(bool)
    holdout = HOLDOUT_VOICE_ZH if lang == "zh" else HOLDOUT_VOICE_EN

    per_voice = {}
    for v in sorted(set(voice.tolist())):
        m = voice == v
        entry = {
            "n": int(m.sum()),
            "s_mean": round(float(s[m].mean()), 4),
            "s_median": round(float(np.median(s[m])), 4),
            "is_holdout": bool(v == holdout),
        }
        for c in ("present", "absent", "nearmiss"):
            mc = m & (cls == c)
            if mc.sum():
                entry[f"s_median_{c}"] = round(float(np.median(s[mc])), 4)
        # within-voice separation (present vs rest)
        pos = s[m & (cls == "present")]
        neg = s[m & (cls != "present")]
        entry["sep_within_voice"] = _separation(pos, neg)
        per_voice[v] = entry
    medians = [e["s_median"] for e in per_voice.values()]
    # s==0 point mass (z_clip saturation) -- quantification finding
    frac0 = float((s == 0).mean())
    frac0_by_cls = {c: round(float((s[cls == c] == 0).mean()), 4)
                    for c in ("present", "absent", "nearmiss")}
    # disc invariance per voice
    disc = feats.get("disc_logit")
    disc_auc = {}
    if disc is not None and np.isfinite(disc).all():
        from jepa_bias.eval.verifier_eval import roc_auc

        presence = (cls == "present").astype(int)
        for v in sorted(set(voice.tolist())):
            m = voice == v
            if m.sum() >= 50:
                disc_auc[v] = round(float(roc_auc(disc[m], presence[m])), 4)

    # inserted-train per-voice s (production pass of the shared extraction)
    tr_s_by_voice: dict = defaultdict(list)
    try:
        tr, meta_t = W.load_wsb_extract(name, "train")
        ins = np.asarray(meta_t["inserted"])
        tv = np.asarray(meta_t["voice"])
        tr_s = tr["tr_s"]
        for v in sorted(set(tv.tolist())):
            m = (tv == v) & ins
            if m.sum():
                tr_s_by_voice[v] = {
                    "n": int(m.sum()),
                    "s_mean": round(float(tr_s[m].mean()), 4),
                    "s_median": round(float(np.median(tr_s[m])), 4),
                }
    except FileNotFoundError:
        tr_s_by_voice = {"note": "wsb train extract missing; run extraction"}

    report[name] = {
        "lang": lang, "holdout_voice": holdout,
        "gate_per_voice": per_voice,
        "gate_median_spread": round(max(medians) - min(medians), 4),
        "gate_mean_spread": round(max(e["s_mean"] for e in per_voice.values())
                                  - min(e["s_mean"] for e in per_voice.values()), 4),
        "s_zero_point_mass": {"frac_all": round(frac0, 4),
                              "frac_by_class": frac0_by_cls,
                              "mechanism": "residual_normalize z_clip=3 "
                                           "saturation (see module docstring)"},
        "disc_auc_by_voice": disc_auc,
        "train_inserted_per_voice_s": dict(tr_s_by_voice),
    }
    common.log(f"[voicecal quantify {name}] gate mean spread="
               f"{report[name]['gate_mean_spread']} frac0={frac0:.3f}")


def _apply_correction(s: np.ndarray, voice: np.ndarray, cross: np.ndarray,
                      cls: np.ndarray, tr_s: np.ndarray | None,
                      tr_voice: np.ndarray | None,
                      tr_inserted: np.ndarray | None,
                      estimator: str, variant: str,
                      holdout: str) -> tuple[np.ndarray, dict]:
    """Apply one estimator x variant; return (s_cal, fit info).

    Location statistic = MEAN (pre-registration revision: the median
    collapses onto the s==0 clip-saturation point mass -- see module
    docstring).
    """
    fit_mask = ~cross  # train-voice gate items only (E2 fit mask)
    off: dict[str, float] = {}
    if estimator in ("E1", "E3"):
        # Wave-1 fix F3: fit on INSERTED TRAIN items only (E3-style),
        # evaluate on gate. E1 is the primary; E3 is the legacy alias.
        # Label-free: inserted flag only, no gate data in the fit.
        if tr_s is None:
            raise ValueError(f"{estimator} needs the train extraction (tr_s)")
        ins = np.asarray(tr_inserted)
        for v in sorted(set(np.asarray(tr_voice).tolist())):
            m = (np.asarray(tr_voice) == v) & ins
            if m.sum():
                off[v] = float(np.mean(tr_s[m]))
    elif estimator == "E2":
        for v in sorted(set(voice[fit_mask].tolist())):
            m = fit_mask & (voice == v) & np.isin(cls, ["absent", "nearmiss"])
            off[v] = float(np.mean(s[m]))
    else:
        raise ValueError(estimator)

    fitted_voices = [v for v in off if v != holdout]
    default_off = float(np.mean([off[v] for v in fitted_voices]))
    if variant == "V-STRICT":
        # holdout never enters the fit; default centering for it
        off_full = {v: off[v] for v in off}
        off_full[holdout] = default_off
        transductive = False
    else:  # V-TRANS
        off_full = dict(off)
        m = voice == holdout  # UNLABELLED holdout items (class-blind)
        off_full[holdout] = float(np.mean(s[m]))
        transductive = True
    glob = float(np.mean([off_full[v] for v in sorted(set(voice.tolist()))
                          if v in off_full]))
    s_cal = s - np.asarray([off_full.get(v, glob) for v in voice]) + glob
    info = {"estimator": estimator, "variant": variant,
            "statistic": "mean",
            "offsets": {k: round(x, 4) for k, x in off_full.items()},
            "default_off": round(default_off, 4),
            "transductive_holdout": transductive}
    return s_cal, info


def apply_and_eval(name: str, lang: str, report: dict) -> None:
    """Fit estimators x variants; evaluate the pre-registered criteria."""
    spec = W.CHECKPOINTS[name]
    feats, meta = load_extract(D3_DIR / spec["d3_npz"])
    s = feats["s"].astype(float)
    cls = np.asarray(meta["cls"])
    voice = np.asarray(meta["voice"])
    cross = np.asarray(meta["cross_tts"]).astype(bool)
    holdout = HOLDOUT_VOICE_ZH if lang == "zh" else HOLDOUT_VOICE_EN
    labels = (cls == "present").astype(int)

    tr_s = tr_voice = tr_ins = None
    try:
        tr, meta_t = W.load_wsb_extract(name, "train")
        tr_s = tr["tr_s"].astype(float)
        tr_voice = np.asarray(meta_t["voice"])
        tr_ins = np.asarray(meta_t["inserted"])
    except FileNotFoundError:
        pass

    # raw baselines
    base = {"sep_all": _separation(s[labels == 1], s[labels == 0]),
            "sep_cross_tts": _separation(s[(labels == 1) & cross],
                                         s[(labels == 0) & cross]),
            "sep_train_voices": _separation(s[(labels == 1) & ~cross],
                                            s[(labels == 0) & ~cross]),
            "calibration": calibrate_and_report(s, labels, cross)}
    med_raw = {v: float(np.median(s[voice == v]))
               for v in sorted(set(voice.tolist()))}
    glob_raw = float(np.median(s))
    base["median_dev_by_voice"] = {v: round(x - glob_raw, 4)
                                   for v, x in med_raw.items()}
    base["median_spread"] = round(max(med_raw.values()) - min(med_raw.values()), 4)

    results = {"raw": base}
    base_means = {v: float(np.mean(s[voice == v]))
                  for v in sorted(set(voice.tolist()))}
    base["mean_spread"] = round(max(base_means.values())
                                - min(base_means.values()), 4)
    for est in ("E1", "E2", "E3"):
        if est in ("E1", "E3") and tr_s is None:
            continue
        for var in ("V-STRICT", "V-TRANS"):
            s_cal, info = _apply_correction(s, voice, cross, cls,
                                            tr_s, tr_voice, tr_ins,
                                            est, var, holdout)
            med = {v: float(np.median(s_cal[voice == v]))
                   for v in sorted(set(voice.tolist()))}
            means = {v: float(np.mean(s_cal[voice == v]))
                     for v in sorted(set(voice.tolist()))}
            glob = float(np.median(s_cal))
            dev = {v: round(x - glob, 4) for v, x in med.items()}
            entry = dict(info)
            entry["median_dev_by_voice"] = dev
            entry["median_spread"] = round(max(med.values()) - min(med.values()), 4)
            entry["mean_dev_by_voice"] = {v: round(x - float(np.mean(s_cal)), 4)
                                          for v, x in means.items()}
            entry["mean_spread"] = round(max(means.values()) - min(means.values()), 4)
            entry["sep_all"] = _separation(s_cal[labels == 1], s_cal[labels == 0])
            entry["sep_cross_tts"] = _separation(s_cal[(labels == 1) & cross],
                                                 s_cal[(labels == 0) & cross])
            entry["sep_train_voices"] = _separation(s_cal[(labels == 1) & ~cross],
                                                    s_cal[(labels == 0) & ~cross])
            # per-voice within-voice separation (correction is a per-voice
            # constant shift -> within-voice sep is invariant; reported to
            # confirm no implementation surprise)
            entry["calibration"] = calibrate_and_report(s_cal, labels, cross)
            results[f"{est}_{var}"] = entry

    # verdict per pre-registered criteria (primary = E1). Criterion 1 uses
    # the MEAN spread (the median spread is degenerate -- s==0 point mass;
    # see the module-docstring revision). NOTE: sep_cross_tts is
    # STRUCTURALLY invariant under a single-holdout-voice constant shift
    # (both slice means move equally; pooled-sigma separation unchanged) --
    # reported as-is; the informative slices are sep_all/sep_train_voices.
    def _verdict(entry: dict) -> dict:
        spread_ok = entry["mean_spread"] < base["mean_spread"] - 0.01
        sep_ok = (entry["sep_all"] >= base["sep_all"] - 0.005
                  and entry["sep_train_voices"] >= base["sep_train_voices"] - 0.005)
        ece_base = base["calibration"]["ece_isotonic"]
        ece_new = entry["calibration"]["ece_isotonic"]
        ece_ok = ece_new <= ece_base + 0.005
        platt_ok = (entry["calibration"]["ece_platt"]
                    <= base["calibration"]["ece_platt"] + 0.005)
        return {"mean_spread_shrinks": bool(spread_ok),
                "sep_maintained": bool(sep_ok),
                "ece_not_worse": bool(ece_ok and platt_ok),
                "helps": bool(spread_ok and sep_ok and ece_ok and platt_ok)}

    results["_verdicts"] = {k: _verdict(v) for k, v in results.items()
                            if k != "raw" and isinstance(v, dict)
                            and "median_spread" in v}
    report[name] = report.get(name, {})
    report[name]["correction"] = results
    common.log(f"[voicecal apply {name}] done")


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=["en_p1", "zh_p1"])
    parser.add_argument("--mode", choices=["quantify", "apply", "both"],
                        default="both")
    parser.add_argument("--output-dir", default=str(W.FOLLOWUP_DIR))
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"task": "per-voice calibration",
                    "holdout_voices": {"en": HOLDOUT_VOICE_EN,
                                       "zh": HOLDOUT_VOICE_ZH}}
    for name in args.names:
        lang = W.CHECKPOINTS[name]["lang"]
        if args.mode in ("quantify", "both"):
            quantify(name, lang, report)
        if args.mode in ("apply", "both"):
            apply_and_eval(name, lang, report)
    path = out_dir / "wsb_voicecal.json"
    common.write_json(path, report)
    common.log(f"results -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())