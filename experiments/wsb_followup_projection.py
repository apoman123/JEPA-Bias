"""WS-B follow-up task 3 -- NUISANCE-SUBSPACE PROJECTION (post-hoc, no retrain).

B's cheapest-first recommendation (WSB_REPRESENTATION_NOTES.md §7.2): take
the top nuisance directions (speaker/backend/SNR probe-discriminative
subspaces) from the linear probe weights, project them out of the window
pool, re-probe. B's success criteria (pre-registered here BEFORE running):

  CONTENT retention : presence p-vs-rest, word-id macro-OvR, phoneme mean
                      AUC each degrade <= 0.02 AUC after projection.
  NUISANCE removal  : speaker macro-OvR (primary, both langs), backend
                      binary (ZH), cross-TTS holdout binary each degrade
                      >= 0.15 AUC after projection.
  GATE impact       : disc head retrained (task-1 frozen-state protocol) on
                      projected final-layer states must not collapse
                      p-vs-rest vs the unprojected head retrain
                      (reported; a collapse > 0.02 means content rode the
                      projected subspace).

Protocol:
- features: B's d3 npz win_L4 (candidate-window pool; the disc-head space)
  + disc_zw (exact score() z_W, for the head retrain).
- direction fitting: battery probes (50/50 seed-0 split, standardize on
  train half, Adam lr1e-2 wd1e-4 400ep full-batch) on the TRAIN half for
  speaker 5-class (softmax rows), cross-TTS binary, backend binary (ZH),
  SNR-proxy regression; weight rows converted to raw space (w/sd) and
  orthonormalized via SVD row space (rank-truncated at 1e-8).
- variants: P_spk (speaker rows only), P_full (speaker+cross+backend+SNR;
  primary), P_seg (P_full + segment-identity top-40 rows; DIAGNOSTIC --
  segment identity conflates speaker+channel+content per B §1.3).
- re-probe: full protocol refit on the PROJECTED train half, evaluated on
  the test half; drops = baseline(unprojected) - projected.
- head retrain on projected final-layer states uses the shared wsb
  extraction (truncation-aware final-layer pools; sanity: extraction
  z_final == score() target, checked in wsb_followup_common.extract).
  Wave-1 fix F1: head-arm nuisance directions are fit on the wsb TRAIN
  extraction (tr_* pools), never on gate data.

Usage (server, CPU):
    ~/JEPA-Bias/.venv-gpu/bin/python experiments/wsb_followup_projection.py \
        --names en_p1 zh_p1 scale_m21 scale_l21
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import wsb_followup_common as W
from d3_probe_battery import load_extract, probe_binary, probe_multiclass, \
    probe_multilabel, probe_regression
from diagnose_modeb import phoneme_ed

D3_DIR = common.OUT_DIR / "d3_representation"
SEED = 0
EPS_SVD = 1e-8


# --------------------------------------------------------------------------
# direction fitting
# --------------------------------------------------------------------------

def _split(n: int, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    half = len(idx) // 2
    return idx[:half], idx[half:]


def _std(X: np.ndarray, tr: np.ndarray):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    return (X - mu) / sd, sd


def _load_train_meta(name: str) -> dict:
    """Train-extraction meta for head-arm direction fitting (Wave-1 F1).

    Returns the wsb train meta with a ``cross_tts`` field added (all
    False: train voices only, no holdout) so the shared fit_directions
    interface is satisfied; head-arm callers pass fit_cross=False and
    discard the cross direction.
    """
    _, meta_t = W.load_wsb_extract(name, "train")
    meta = dict(meta_t)
    meta.setdefault("cross_tts", [False] * len(meta["voice"]))
    return meta


def fit_directions(X: np.ndarray, meta: dict, lang: str,
                   tr: np.ndarray, fit_cross: bool = True) \
        -> dict[str, np.ndarray]:
    """Fit nuisance probes on the train half; return raw-space directions.

    Args:
        X: (N, d) features (train half used for fitting).
        meta: dict with voice / cross_tts / seg_id arrays.
        lang: "en" | "zh".
        tr: train-half indices.

    Returns:
        {"speaker": (k,d), "cross": (d,), "backend": (d,) or None,
         "snr": (d,), "segment": (k,d)} direction stacks (raw space).
    """
    dirs: dict[str, np.ndarray] = {}
    # speaker 5-class softmax
    voice = np.asarray(meta["voice"])
    speakers = sorted(set(voice.tolist()))
    y_spk = np.asarray([speakers.index(v) for v in voice])
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    probe = torch.nn.Linear(X.shape[1], len(speakers))
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-4)
    yt = torch.tensor(y_spk, dtype=torch.long)
    for _ in range(400):
        opt.zero_grad()
        Fn.cross_entropy(probe(Xt[tr]), yt[tr]).backward()
        opt.step()
    dirs["speaker"] = torch.tensor(probe.weight.detach().numpy() / sd[None, :])
    # cross-TTS holdout binary (skipped for train-extraction fits: the
    # wsb train set has no holdout voices, so the label is constant)
    if fit_cross:
        y_cross = np.asarray(meta["cross_tts"]).astype(int)
        p = torch.nn.Linear(X.shape[1], 1)
        opt = torch.optim.Adam(p.parameters(), lr=1e-2, weight_decay=1e-4)
        yct = torch.tensor(y_cross, dtype=torch.float32)
        for _ in range(400):
            opt.zero_grad()
            Fn.binary_cross_entropy_with_logits(p(Xt[tr]).squeeze(-1),
                                                yct[tr]).backward()
            opt.step()
        dirs["cross"] = torch.tensor(p.weight.detach().numpy()[0] / sd)
    else:
        dirs["cross"] = None
    # backend binary (ZH only; EN gate is all-piper -> n/a)
    if lang == "zh":
        y_be = np.asarray([0 if str(v).startswith("piper:") else 1
                           for v in voice])
        p = torch.nn.Linear(X.shape[1], 1)
        opt = torch.optim.Adam(p.parameters(), lr=1e-2, weight_decay=1e-4)
        ybt = torch.tensor(y_be, dtype=torch.float32)
        for _ in range(400):
            opt.zero_grad()
            Fn.binary_cross_entropy_with_logits(p(Xt[tr]).squeeze(-1),
                                                ybt[tr]).backward()
            opt.step()
        dirs["backend"] = torch.tensor(p.weight.detach().numpy()[0] / sd)
    else:
        dirs["backend"] = None
    # SNR proxy regression (noise-floor proxy column lives in the npz)
    return dirs


def fit_snr_direction(X: np.ndarray, snr: np.ndarray, tr: np.ndarray,
                      sd: np.ndarray) -> np.ndarray:
    """Linear-regression probe direction for the noise-floor proxy."""
    Xt = torch.tensor((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-8),
                      dtype=torch.float32)
    y = torch.tensor((snr - snr[tr].mean()) / (snr[tr].std() + 1e-8),
                     dtype=torch.float32)
    p = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(p.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(400):
        opt.zero_grad()
        Fn.mse_loss(p(Xt[tr]).squeeze(-1), y[tr]).backward()
        opt.step()
    return torch.tensor(p.weight.detach().numpy()[0] / sd)


def fit_segment_direction(X: np.ndarray, seg: np.ndarray,
                          tr: np.ndarray, sd: np.ndarray,
                          min_count: int = 4, top_k: int = 40) -> np.ndarray:
    """Segment-identity softmax rows (top segs, battery protocol).

    NOTE: standardization + split are computed WITHIN the kept subset (the
    global `tr`/`sd` args index the full X and are not valid here).
    """
    counts = Counter(seg.tolist())
    top = [s for s, c in counts.most_common(top_k) if c >= min_count]
    if len(top) < 2:
        return np.zeros((0, X.shape[1]))
    seg_idx = {s: i for i, s in enumerate(top)}
    keep = np.asarray([seg[i] in seg_idx for i in range(len(seg))])
    y = np.asarray([seg_idx[seg[i]] for i in range(len(seg)) if keep[i]])
    Xk_raw = X[keep]
    # split within the kept subset using the same seed protocol
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(Xk_raw))
    half = len(idx) // 2
    trl = idx[:half]
    mu_k = Xk_raw[trl].mean(0)
    sd_k = Xk_raw[trl].std(0) + 1e-8
    Xk = torch.tensor((Xk_raw - mu_k) / sd_k, dtype=torch.float32)
    p = torch.nn.Linear(X.shape[1], len(top))
    opt = torch.optim.Adam(p.parameters(), lr=1e-2, weight_decay=1e-4)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(400):
        opt.zero_grad()
        Fn.cross_entropy(p(Xk[trl]), yt[trl]).backward()
        opt.step()
    return torch.tensor(p.weight.detach().numpy() / sd_k[None, :])


def orthogonalize(dirs: list[np.ndarray]) -> np.ndarray:
    """Orthonormal basis (d, r) of the stacked direction row space (SVD).

    Accepts a mix of 1-D (d,) and 2-D (k,d) direction stacks; empty/None
    entries are skipped. Returns (d, 0) when no directions remain.
    """
    stack = []
    d_dim = None
    for d in dirs:
        if d is None:
            continue
        d = np.asarray(d, dtype=np.float64)
        if d.size == 0:
            continue
        d2 = d.reshape(1, -1) if d.ndim == 1 else d
        stack.append(d2)
        d_dim = d2.shape[1]
    if not stack:
        return np.zeros((0, 0))
    D = np.concatenate(stack, axis=0)
    U, S, Vh = np.linalg.svd(D, full_matrices=False)
    r = int((S > EPS_SVD * S[0]).sum())
    return Vh[:r].T  # (d, r), orthonormal columns


def project(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """z' = z - Q Q^T z (Q: (d, r) orthonormal columns)."""
    if Q.shape[1] == 0:
        return X
    return X - (X @ Q) @ Q.T


# --------------------------------------------------------------------------
# probe battery on (possibly projected) features
# --------------------------------------------------------------------------

def reprobe(X: np.ndarray, meta: dict, feats: dict, lang: str) -> dict:
    """Content + nuisance probes under the battery protocol (test-half AUC)."""
    cls = np.asarray(meta["cls"])
    voice = np.asarray(meta["voice"])
    cross = np.asarray(meta["cross_tts"]).astype(bool)
    presence = (cls == "present").astype(int)
    out: dict = {}
    out["presence_rest"] = probe_binary(X, presence, n_perm=5).get("test_auc")
    # word identity (present items)
    word = np.asarray(meta["word"])
    pres_w = np.where(cls == "present")[0]
    uniq_w = sorted(set(word[pres_w].tolist()))
    if len(uniq_w) >= 8:
        w_idx = {w: i for i, w in enumerate(uniq_w)}
        y_w = np.asarray([w_idx[word[i]] for i in pres_w])
        r = probe_multiclass(X[pres_w], y_w)
        out["word_id_macro_ovr"] = r.get("macro_ovr_auc")
        out["word_id_n_classes"] = len(uniq_w)
    # phoneme identity (multi-label, spoken word, symbols >= 30)
    import wsb_followup_common as WC
    g2p, _, _, _ = WC.setup_lang(lang)
    nm_word = np.asarray(meta["nm_word"])
    spoken = np.asarray([word[i] if cls[i] == "present" else nm_word[i]
                         for i in range(len(cls))])
    phn_mask = cls != "absent"
    sym_count = Counter()
    phon_cache = {}
    for w in spoken[phn_mask]:
        if w not in phon_cache:
            try:
                phon_cache[w] = list(g2p(w))
            except Exception:
                phon_cache[w] = None
        if phon_cache[w]:
            sym_count.update(phon_cache[w])
    symbols = [s for s, c in sym_count.most_common() if c >= 30]
    if symbols:
        phn_idx = np.where(phn_mask)[0]
        Y = np.zeros((len(phn_idx), len(symbols)), dtype=int)
        for r_i, i in enumerate(phn_idx):
            p = phon_cache.get(spoken[i])
            if p:
                for s_pos, s in enumerate(symbols):
                    if s in p:
                        Y[r_i, s_pos] = 1
        out["phoneme_mean_auc"] = probe_multilabel(X[phn_idx], Y).get("mean_auc")
        out["phoneme_n_symbols"] = len(symbols)
    # nuisance
    speakers = sorted(set(voice.tolist()))
    y_spk = np.asarray([speakers.index(v) for v in voice])
    out["speaker_macro_ovr"] = probe_multiclass(X, y_spk).get("macro_ovr_auc")
    out["speaker_holdout_binary"] = probe_binary(X, cross.astype(int),
                                                 n_perm=5).get("test_auc")
    if lang == "zh":
        y_be = np.asarray([0 if str(v).startswith("piper:") else 1
                           for v in voice])
        out["backend_binary"] = probe_binary(X, y_be, n_perm=5).get("test_auc")
    snr = feats.get("noise_p10")
    if snr is not None:
        out["snr_rho"] = probe_regression(X, snr.astype(float)).get("spearman_rho_test")
    return out


# --------------------------------------------------------------------------
# main task
# --------------------------------------------------------------------------

def run(name: str, lang: str, report: dict, head_retrain: bool) -> None:
    spec = W.CHECKPOINTS[name]
    feats, meta = load_extract(D3_DIR / spec["d3_npz"])
    X = feats["win_L4"].astype(np.float64)
    zw = feats["disc_zw"].astype(np.float64)
    snr = feats["noise_p10"].astype(np.float64)
    tr, te = _split(len(X))
    _, sd = _std(X, tr)

    dirs = fit_directions(X, meta, lang, tr)
    dirs["snr"] = fit_snr_direction(X, snr, tr, sd)
    dirs["segment"] = fit_segment_direction(X, np.asarray(meta["seg_id"]),
                                            tr, sd)
    variants = {
        "P_spk": orthogonalize([dirs["speaker"]]),
        "P_full": orthogonalize([dirs["speaker"], dirs["cross"],
                                 dirs["backend"], dirs["snr"]]),
        "P_seg": orthogonalize([dirs["speaker"], dirs["cross"],
                                dirs["backend"], dirs["snr"],
                                dirs["segment"]]),
    }
    entry: dict = {"lang": lang, "size": spec["size"],
                   "n_dims": {"spk": dirs["speaker"].shape[0],
                              "full": variants["P_full"].shape[1],
                              "seg": variants["P_seg"].shape[1],
                              "d_model": X.shape[1]}}
    base = reprobe(X, meta, feats, lang)
    entry["baseline"] = base
    for vname, Q in variants.items():
        Xp = project(X, Q)
        rp = reprobe(Xp, meta, feats, lang)
        drops = {}
        for k in base:
            if base[k] is not None and rp.get(k) is not None:
                drops[k] = round(base[k] - rp[k], 4)
        content = [drops.get(k) for k in ("presence_rest",
                                          "word_id_macro_ovr",
                                          "phoneme_mean_auc")
                   if drops.get(k) is not None]
        nuis_primary = [drops.get(k) for k in ("speaker_macro_ovr",)
                        if drops.get(k) is not None]
        if lang == "zh" and drops.get("backend_binary") is not None:
            nuis_primary.append(drops["backend_binary"])
        entry[vname] = {
            "rank": int(Q.shape[1]),
            "reprobe": rp,
            "drops": drops,
            "criteria": {
                "content_max_drop": round(max(content), 4) if content else None,
                "content_pass": bool(content and max(content) <= 0.02),
                "nuis_min_drop": round(min(nuis_primary), 4) if nuis_primary else None,
                "nuis_pass": bool(nuis_primary and min(nuis_primary) >= 0.15),
            },
        }
        common.log(f"[projection {name}/{vname}] rank={Q.shape[1]} "
                   f"content_drop={entry[vname]['criteria']['content_max_drop']} "
                   f"nuis_drop={entry[vname]['criteria']['nuis_min_drop']} "
                   f"pass={entry[vname]['criteria']['content_pass'] and entry[vname]['criteria']['nuis_pass']}")

    # ---- gate impact: head retrain on projected z (wsb extraction) -------
    if head_retrain:
        try:
            trf, _ = W.load_wsb_extract(name, "train")
            gtf, meta_g = W.load_wsb_extract(name, "gate")
        except FileNotFoundError:
            entry["head_retrain"] = {"note": "wsb extract missing; skipped"}
            report[name] = entry
            return
        d_model = {"S": 192, "M": 384, "L": 768}[spec["size"]]
        summary = common.read_json(W.FOLLOWUP_DIR /
                                   f"wsb_extract_{name}_summary.json")
        final_key = summary["layer_keys"][-1]  # L4 (S) / L6 (M) / L12 (L)
        # Wave-1 fix F1: fit head-arm directions on the wsb TRAIN
        # extraction (tr_* pools), NOT on gate disc_zw. All train items
        # are legitimate fit data (the heads train on them too); gate
        # items are eval-only. The train extraction carries voice labels
        # but no cross_tts / SNR-proxy fields, so the head-arm Q is
        # speaker (+ backend, ZH) only -- cross/SNR directions cannot be
        # fit without gate data and are omitted rather than leaked.
        trf_meta = _load_train_meta(name)
        X_tr = trf[f"tr_{final_key}"].astype(np.float64)
        dirs_tr = fit_directions(
            X_tr, trf_meta, lang, np.arange(len(X_tr)), fit_cross=False)
        Q_zw = orthogonalize([dirs_tr["speaker"], dirs_tr["backend"]])
        cls = np.asarray(meta_g["cls"])
        voice = np.asarray(meta_g["voice"])
        cross = np.asarray(meta_g["cross_tts"]).astype(bool)
        y_tr = torch.tensor(trf["prod_label"].astype(np.float32))
        heads = {}
        for vname, use_proj in (("unprojected", False), ("P_full", True)):
            z_tr = trf[f"tr_{final_key}"].astype(np.float64)
            z_g = gtf[f"g_{final_key}"].astype(np.float64)
            if use_proj:
                z_tr = project(z_tr, Q_zw)
                z_g = project(z_g, Q_zw)
            head, _ = W.train_head(
                W.head_input(z_tr, trf["tr_eh_pos"], trf["tr_eh_nm"]),
                y_tr, d_model)
            logits = W.head_logits(head, z_g, gtf["g_eh_pos"], gtf["g_eh_nm"])
            heads[vname] = W.gate_metrics(logits, cls, voice, cross)
        entry["head_retrain"] = {
            "note": "frozen-state head protocol (task 1); Wave-1 fix F1: "
                    "directions fit on wsb train extraction tr_* pools "
                    "(speaker + backend ZH only; no gate data in fit)",
            "rank_zw": int(Q_zw.shape[1]),
            "heads": heads,
        }
        common.log(f"[projection {name} head] unproj={heads['unprojected']['p_vs_rest_auc']}"
                   f" proj={heads['P_full']['p_vs_rest_auc']}")
    report[name] = entry


def mode_rank_sweep(names: list[str], n_ens: int = 20) -> dict:
    """Diagnostic: how much nuisance subspace DOES it take to move speaker AUC?

    B's criterion failed at rank 5-7 (top probe-weight directions). This
    sweep fits an ENSEMBLE of bootstrap speaker probes (n_ens x 5-class
    weight rows, 80% subsamples of the train half), orthonormalizes the
    union (rank grows with ensemble diversity), projects, and re-probes
    speaker macro-OvR + presence. If the drop stays small even at large
    rank, the speaker signal is high-dimensional/diffuse and low-rank
    projection cannot meet the >=0.15 criterion.
    """
    report: dict = {"task": "projection rank sweep (diagnostic)",
                    "n_ens": n_ens}
    for name in names:
        spec = W.CHECKPOINTS[name]
        lang = spec["lang"]
        feats, meta = load_extract(D3_DIR / spec["d3_npz"])
        X = feats["win_L4"].astype(np.float64)
        tr, te = _split(len(X))
        voice = np.asarray(meta["voice"])
        speakers = sorted(set(voice.tolist()))
        y_spk = np.asarray([speakers.index(v) for v in voice])
        cls = np.asarray(meta["cls"])
        presence = (cls == "present").astype(int)
        base_spk = probe_multiclass(X, y_spk).get("macro_ovr_auc")
        base_pres = probe_binary(X, presence, n_perm=0).get("test_auc")
        curve = []
        dirs_pool: list[np.ndarray] = []
        for e in range(n_ens):
            rng = np.random.default_rng(e)
            sub = rng.choice(tr, size=int(0.8 * len(tr)), replace=False)
            mu, sd = X[sub].mean(0), X[sub].std(0) + 1e-8
            Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
            yt = torch.tensor(y_spk, dtype=torch.long)
            p = torch.nn.Linear(X.shape[1], len(speakers))
            opt = torch.optim.Adam(p.parameters(), lr=1e-2, weight_decay=1e-4)
            for _ in range(400):
                opt.zero_grad()
                Fn.cross_entropy(p(Xt[sub]), yt[sub]).backward()
                opt.step()
            dirs_pool.append(torch.tensor(
                p.weight.detach().numpy() / sd[None, :]))
            Q = orthogonalize(dirs_pool)
            Xp = project(X, Q)
            spk = probe_multiclass(Xp, y_spk).get("macro_ovr_auc")
            pres = probe_binary(Xp, presence, n_perm=0).get("test_auc")
            curve.append({"rank": int(Q.shape[1]), "ens": e + 1,
                          "speaker_macro_ovr": spk,
                          "speaker_drop": round(base_spk - spk, 4)
                          if spk is not None else None,
                          "presence": pres,
                          "presence_drop": round(base_pres - pres, 4)
                          if pres is not None else None})
            if (e + 1) % 5 == 0:
                common.log(f"[rank-sweep {name}] ens={e + 1} rank={Q.shape[1]} "
                           f"spk_drop={curve[-1]['speaker_drop']} "
                           f"pres_drop={curve[-1]['presence_drop']}")
        report[name] = {"lang": lang, "base_speaker_macro_ovr": base_spk,
                        "base_presence": base_pres, "curve": curve}
    return report


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+",
                        default=["en_p1", "zh_p1", "scale_m21", "scale_l21"])
    parser.add_argument("--mode", choices=["run", "rank-sweep"], default="run")
    parser.add_argument("--no-head-retrain", action="store_true")
    parser.add_argument("--n-ens", type=int, default=20)
    parser.add_argument("--output-dir", default=str(W.FOLLOWUP_DIR))
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "rank-sweep":
        report = mode_rank_sweep(args.names, n_ens=args.n_ens)
        path = out_dir / "wsb_projection_rank_sweep.json"
    else:
        report = {"task": "nuisance-subspace projection",
                  "criteria": {"content_max_drop <= 0.02": "presence/word-id/phoneme",
                               "nuis_min_drop >= 0.15": "speaker macro-OvR (+backend ZH)"}}
        for name in args.names:
            lang = W.CHECKPOINTS[name]["lang"]
            run(name, lang, report, head_retrain=not args.no_head_retrain)
        path = out_dir / "wsb_projection.json"
    common.write_json(path, report)
    common.log(f"results -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())