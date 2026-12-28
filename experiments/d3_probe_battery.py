"""WS-D D3.1 extended representation probe battery (CPU analysis).

Runs the full probe battery from a cached d3_extract npz (see d3_extract.py).
Reframes the captured-vs-rejected taxonomy per the 2026-12-28 direction
update:

  CAPTURED ("keep" side)  -- content + context:
    presence_rest     present vs rest (binary, all gate items)
    gate_ed{1,2}      present vs nearmiss stratified by the item's own
                      phoneme ED (D1 continuity: reproduces the MODEB
                      0.5389/0.5775 protocol on pooled z_W)
    ed_pair{1..5}     present-vs-distractor AUDIO pairs at phoneme ED k
                      (signed-difference linear probe; extends D1 to ED 3-5
                      which the gate nm_map does not cover)
    word_same_diff    same-word vs different-word audio pairs (present items)
    phoneme_id        multi-label per-phoneme identity decode (mean AUC)
    ctx_seg_topk      background segment identity (OvR macro AUC) --
                      context/channel MIXTURE, interpret with care
    ctx_nwords        background text word-count (median split)
    ctx_presence      presence probe on OUT-OF-WINDOW context pool
                      (leakage control: should be ~0.5)

  LEAKAGE ("remove" side) -- acoustic nuisance:
    speaker           voice identity, 5-class (accuracy + macro OvR AUC)
    backend           TTS backend binary (ZH only: piper vs edge-tts;
                      EN gate is all-piper -> reported as not-applicable)
    snr_proxy         noise-floor proxy (p10 frame log-mel): Spearman rho
                      of a linear-regression probe + median-split AUC

  Feature sets: win_embed (patch+pos), win_L1..win_L4 (per transformer
  layer, candidate-window pool), utt_L4 (whole-utterance pool), ctx_L4
  (out-of-window pool). Layer-wise map = which layer carries presence vs
  near-miss vs nuisance (RC1 resolution question).

  Voice slices: every binary window probe additionally reported on the
  cross_tts (holdout-voice) slice vs the train-voice slice, plus a
  voice-generalization delta (train probe on train-voice items, test on
  holdout-voice items). Gate-score leakage per voice from the saved
  disc_logit / s arrays.

Protocol (per diagnose_modeb.py, extended):
  - 50/50 train/test split (seed 0), standardized on train half;
  - logistic probe: Adam lr 1e-2, wd 1e-4, 400 epochs, full-batch;
  - permutation null: 20 label shuffles -> mean + p95 test AUC;
  - 95% CI: 200x bootstrap resample of the test half;
  - train AUC reported (overfitting gap).

Usage (CPU is fine):
    .venv-gpu/bin/python experiments/d3_probe_battery.py \
        --extract outputs/experiments/d3_representation/d3_extract_en_p1.npz \
        --name en_p1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from diagnose_modeb import phoneme_ed, linear_probe_auc  # noqa: F401
from jepa_bias.eval.verifier_eval import roc_auc

WIN_SETS = ("win_embed", "win_L1", "win_L2", "win_L3", "win_L4")
GLOBAL_SETS = ("utt_L4", "ctx_L4")
SEED = 0
N_PERM = 20
N_BOOT = 200


# --------------------------------------------------------------------------
# probe helpers
# --------------------------------------------------------------------------

def _std_fit(X: torch.Tensor, y: torch.Tensor, tr: np.ndarray):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    return (X - mu) / sd


def probe_binary(X: np.ndarray, y: np.ndarray, seed: int = SEED,
                 epochs: int = 400, n_perm: int = N_PERM) -> dict:
    """Standard linear probe with permutation null + bootstrap CI.

    Args:
        X: (N, d) features.
        y: (N,) 0/1 labels.
        seed: split seed.
        epochs: Adam steps.

    Returns:
        Dict with test/train AUC, CI, permutation stats, n.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]
    if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
        return {"n": int(len(X)), "note": "degenerate split"}
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    Xt = _std_fit(Xt, yt, tr)
    probe = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            probe(Xt[tr]).squeeze(-1), yt[tr])
        loss.backward()
        opt.step()
    with torch.no_grad():
        p_te = torch.sigmoid(probe(Xt[te]).squeeze(-1)).numpy()
        p_tr = torch.sigmoid(probe(Xt[tr]).squeeze(-1)).numpy()
    auc_te = float(roc_auc(p_te, y[te]))
    auc_tr = float(roc_auc(p_tr, y[tr]))

    # bootstrap CI on the test half
    brng = np.random.default_rng(seed + 1)
    boots = []
    for _ in range(N_BOOT):
        s = brng.integers(0, len(te), len(te))
        if len(np.unique(y[te][s])) < 2:
            continue
        boots.append(roc_auc(p_te[s], y[te][s]))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] \
        if boots else [None, None]

    # permutation null
    prng = np.random.default_rng(seed + 2)
    perms = []
    for _ in range(n_perm):
        yp = prng.permutation(y)
        if len(np.unique(yp)) < 2:
            continue
        r2 = np.random.default_rng(seed)
        i2 = r2.permutation(len(X))
        h2 = len(i2) // 2
        tr2, te2 = i2[:h2], i2[h2:]
        if len(np.unique(yp[tr2])) < 2 or len(np.unique(yp[te2])) < 2:
            continue
        Xp = _std_fit(torch.tensor(X, dtype=torch.float32), None, tr2)
        prb = torch.nn.Linear(X.shape[1], 1)
        optp = torch.optim.Adam(prb.parameters(), lr=1e-2, weight_decay=1e-4)
        ytp = torch.tensor(yp, dtype=torch.float32)
        for _ in range(epochs):
            optp.zero_grad()
            F.binary_cross_entropy_with_logits(
                prb(Xp[tr2]).squeeze(-1), ytp[tr2]).backward()
            optp.step()
        with torch.no_grad():
            pp = torch.sigmoid(prb(Xp[te2]).squeeze(-1)).numpy()
        perms.append(float(roc_auc(pp, yp[te2])))
    return {
        "n": int(len(X)), "n_pos": int(y.sum()),
        "test_auc": round(auc_te, 4), "train_auc": round(auc_tr, 4),
        "ci95": [round(ci[0], 4), round(ci[1], 4)],
        "perm_mean": round(float(np.mean(perms)), 4) if perms else None,
        "perm_p95": round(float(np.percentile(perms, 95)), 4) if perms else None,
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation without scipy (average ranks for ties)."""
    def ranks(x):
        sx = np.asarray(x, dtype=float)
        uniq, inv = np.unique(sx, return_inverse=True)
        counts = np.bincount(inv)
        # average rank per unique value
        order = np.argsort(counts.cumsum())
        avg = np.empty(len(uniq))
        csum = counts.cumsum()
        start = csum - counts
        avg[:] = (start + csum + 1) / 2.0
        return avg[inv]
    ra, rb = ranks(a), ranks(b)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def probe_regression(X: np.ndarray, y: np.ndarray, seed: int = SEED,
                     epochs: int = 400) -> dict:
    """Linear-regression probe: Spearman rho on the test half + median-split AUC."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    mu, sd = Xt[tr].mean(0), Xt[tr].std(0) + 1e-8
    Xt = (Xt - mu) / sd
    ymu, ysd = yt[tr].mean(), yt[tr].std() + 1e-8
    ytn = (yt - ymu) / ysd
    probe = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        F.mse_loss(probe(Xt[tr]).squeeze(-1), ytn[tr]).backward()
        opt.step()
    with torch.no_grad():
        p_te = probe(Xt[te]).squeeze(-1).numpy()
    rho = _spearman(p_te, y[te])
    med = float(np.median(y))
    ybin = (y > med).astype(int)
    split = probe_binary(X, ybin, seed=seed, epochs=epochs)
    return {
        "n": int(len(X)),
        "spearman_rho_test": round(rho, 4),
        "median_split": split,
    }


def probe_multiclass(X: np.ndarray, y: np.ndarray, seed: int = SEED,
                     epochs: int = 400) -> dict:
    """Softmax linear probe: accuracy + macro OvR AUC + permutation accuracy null."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]
    classes = np.unique(y)
    K = len(classes)
    cmap = {c: i for i, c in enumerate(classes)}
    yi = np.asarray([cmap[v] for v in y])
    if len(np.unique(yi[tr])) < 2:
        return {"n": int(len(X)), "note": "degenerate split"}
    Xt = torch.tensor(X, dtype=torch.float32)
    Xt = _std_fit(Xt, None, tr)
    yt = torch.tensor(yi, dtype=torch.long)
    probe = torch.nn.Linear(X.shape[1], K)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(probe(Xt[tr]), yt[tr]).backward()
        opt.step()
    with torch.no_grad():
        logits = probe(Xt)
        p_te = torch.softmax(logits[te], dim=-1).numpy()
    pred = p_te.argmax(1)
    acc = float((pred == yi[te]).mean())
    # macro OvR AUC from softmax prob of the positive class
    aucs = []
    for c in range(K):
        pos = (yi[te] == c).astype(int)
        if pos.sum() == 0 or pos.sum() == len(pos):
            continue
        aucs.append(float(roc_auc(p_te[:, c], pos)))
    # permutation accuracy null
    prng = np.random.default_rng(seed + 2)
    perm_acc = []
    for _ in range(N_PERM):
        yp = prng.permutation(yi)
        r2 = np.random.default_rng(seed)
        i2 = r2.permutation(len(X))
        h2 = len(i2) // 2
        tr2, te2 = i2[:h2], i2[h2:]
        if len(np.unique(yp[tr2])) < 2:
            continue
        prb = torch.nn.Linear(X.shape[1], K)
        optp = torch.optim.Adam(prb.parameters(), lr=1e-2, weight_decay=1e-4)
        ytp = torch.tensor(yp, dtype=torch.long)
        for _ in range(min(epochs, 200)):
            optp.zero_grad()
            F.cross_entropy(prb(Xt[tr2]), ytp[tr2]).backward()
            optp.step()
        with torch.no_grad():
            pp = prb(Xt[te2]).argmax(-1).numpy()
        perm_acc.append(float((pp == yp[te2]).mean()))
    return {
        "n": int(len(X)), "n_classes": int(K),
        "accuracy": round(acc, 4),
        "chance": round(1.0 / K, 4),
        "macro_ovr_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "perm_acc_mean": round(float(np.mean(perm_acc)), 4) if perm_acc else None,
        "perm_acc_p95": round(float(np.percentile(perm_acc, 95)), 4) if perm_acc else None,
    }


def probe_multilabel(X: np.ndarray, Y: np.ndarray, seed: int = SEED,
                     epochs: int = 400, min_pos: int = 30) -> dict:
    """One-vs-rest logistic probes per label; report mean/median test AUC.

    Args:
        X: (N, d) features.
        Y: (N, L) 0/1 label matrix.
        seed: split seed.
        epochs: Adam steps per probe.
        min_pos: skip labels with fewer positives than this.

    Returns:
        Dict with per-label AUCs summarized (mean, median, n_labels, null).
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]
    aucs, nulls = [], []
    kept = 0
    for l in range(Y.shape[1]):
        y = Y[:, l]
        if y.sum() < min_pos:
            continue
        kept += 1
        r = probe_binary(X, y.astype(int), seed=seed, epochs=epochs, n_perm=5)
        if "test_auc" not in r:
            continue
        aucs.append(r["test_auc"])
        if r.get("perm_mean") is not None:
            nulls.append(r["perm_mean"])
    return {
        "n": int(len(X)), "n_labels_tested": kept,
        "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "median_auc": round(float(np.median(aucs)), 4) if aucs else None,
        "perm_mean_avg": round(float(np.mean(nulls)), 4) if nulls else None,
        "per_label_auc": [round(a, 4) for a in sorted(aucs)],
    }


def pair_difference_probe(Xa: np.ndarray, Xb: np.ndarray,
                          y_same: np.ndarray, seed: int = SEED,
                          epochs: int = 400) -> dict:
    """Probe on |a - b| feature differences: same-pair vs different-pair.

    Args:
        Xa: (P, d) first member of each pair.
        Xb: (P, d) second member.
        y_same: (P,) 1 if the pair shares the target identity.
        seed: split seed.
        epochs: Adam steps.

    Returns:
        probe_binary result on the difference features.
    """
    d = np.abs(Xa - Xb)
    return probe_binary(d, y_same, seed=seed, epochs=epochs)


# --------------------------------------------------------------------------
# battery
# --------------------------------------------------------------------------

def load_extract(path: Path) -> tuple[dict, dict]:
    """Load the cached extraction npz + meta json."""
    z = np.load(path)
    feats = {k: z[k] for k in z.files}
    meta_path = path.with_name(path.stem.replace(".npz", "") + "_meta.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return feats, meta


def run_battery(feats: dict, meta: dict, lang: str, name: str,
                out_dir: Path, quick: bool = False) -> dict:
    """Run every probe target x feature set; write + return the report."""
    cls = np.asarray(meta["cls"])
    voice = np.asarray(meta["voice"])
    cross = np.asarray(meta["cross_tts"]).astype(bool)
    seg = np.asarray(meta["seg_id"])
    word = np.asarray(meta["word"])
    nm_word = np.asarray(meta["nm_word"])
    # ed / text_nwords are numeric -> cached in the npz feats, not meta
    ed = np.asarray(feats.get("ed", meta.get("ed")))
    text_nw = np.asarray(feats.get("text_nwords", meta.get("text_nwords")))
    presence = (cls == "present").astype(int)
    speakers = sorted(set(voice.tolist()))

    report: dict = {"meta": {
        "name": name, "lang": lang, "n": int(len(cls)),
        "class_counts": dict(Counter(cls.tolist())),
        "speakers": speakers,
        "ed_counts": {str(k): int(v) for k, v in Counter(ed.tolist()).items()},
        "protocol": "50/50 split seed 0; Adam lr1e-2 wd1e-4 400ep; "
                    f"{N_PERM} permutations; {N_BOOT}x bootstrap CI",
        "ed_pair_caveat": "CONFOUNDED by design: same-word pairs share the "
                          "cached TTS render (near-identical inserted audio) "
                          "and 67% share voice vs 20% for random pairs -> "
                          "the pair-difference AUC measures render/voice "
                          "identity, NOT phonetic-detail capture. The "
                          "gate ED-strata probe (present vs nearmiss, "
                          "DIFFERENT renders) and word_identity are the "
                          "honest acoustic-detail/content measures.",
    }}

    def F_set(key: str) -> np.ndarray:
        return feats[key]

    # dynamic layer sets: whatever win_* keys the extraction cached
    # (M/L-level encoders have more layers than the S default).
    def _layer_order(k: str) -> tuple:
        return (0, k) if k == "win_embed" else (1, int(k.replace("win_L", "")))
    win_sets = tuple(sorted((k for k in feats if k.startswith("win_")),
                            key=_layer_order))

    results: dict = {}

    # ---- 1. presence (present vs rest), per feature set -----------------
    pres_res: dict = {}
    for fs in win_sets + GLOBAL_SETS:
        X = F_set(fs)
        r = probe_binary(X, presence)
        # voice slices
        r["slice_train_voices"] = probe_binary(X[~cross], presence[~cross])
        r["slice_cross_tts"] = probe_binary(X[cross], presence[cross])
        # voice generalization: train on train-voice, test on holdout-voice
        d_cross = r["slice_cross_tts"].get("test_auc")
        d_train = r["slice_train_voices"].get("test_auc")
        r["voice_gen_delta"] = (round(d_cross - d_train, 4)
                                if d_cross is not None and d_train is not None
                                else None)
        pres_res[fs] = r
    results["presence_rest"] = pres_res

    # ---- 2. gate ED strata (present vs nearmiss, item's own ED) ---------
    pm = np.isin(cls, ["present", "nearmiss"])
    gate_ed: dict = {}
    strata = [("ed0", ed == 0), ("ed1", ed == 1), ("ed2", ed == 2),
              ("ed3plus", ed >= 3)]
    for sname, smask in strata:
        m = pm & smask
        if m.sum() < 40:
            gate_ed[sname] = {"n": int(m.sum()), "note": "insufficient"}
            continue
        y = (cls[m] == "present").astype(int)
        for fs in ("win_L4", "utt_L4", "ctx_L4"):
            r = probe_binary(F_set(fs)[m], y)
            gate_ed.setdefault(sname, {})[fs] = r
    results["gate_nearmiss_ed"] = gate_ed

    # ---- 3. ED-pair probes (present audio vs distractor audio at ED k) --
    # Build pairs from PRESENT items only: (audio of word w, audio of word
    # w') where phoneme ED(w, w') == k -> signed/abs difference probe asks
    # "can the representation tell these two words apart at ED k?" Label 1
    # = same word (w vs w), 0 = ED-k pair (w vs w'). Same-word pairs are
    # resampled duplicates of present items.
    ed_pairs: dict = {}
    pres_idx = np.where(cls == "present")[0]
    words_pres = word[pres_idx]
    uniq_words = sorted(set(words_pres.tolist()))
    # phoneme cache
    if not quick:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if lang == "en":
            from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p
            _g2p = make_en_g2p(load_cmudict(ensure_cmudict(common.DATA_DIR / "cmu")))
        else:
            import zh_lang
            _g2p = zh_lang.zh_g2p
        phon_cache: dict = {}
        for w in uniq_words:
            try:
                phon_cache[w] = list(_g2p(w))
            except Exception:
                phon_cache[w] = None
        rngp = np.random.default_rng(7)
        # pool position map: global item index -> position in pres_idx
        pos_map = {int(g): p for p, g in enumerate(pres_idx)}
        Xa_pool = {fs: F_set(fs)[pres_idx] for fs in win_sets + GLOBAL_SETS}
        for K in (1, 2, 3, 4, 5):
            diff_a, diff_b = [], []
            attempts = 0
            while len(diff_a) < 300 and attempts < 30000:
                attempts += 1
                i1, i2 = rngp.choice(pres_idx, 2, replace=False)
                w1, w2 = word[i1], word[i2]
                if phon_cache.get(w1) is None or phon_cache.get(w2) is None:
                    continue
                d = phoneme_ed(phon_cache[w1], phon_cache[w2])
                if d == K:
                    diff_a.append(int(i1)); diff_b.append(int(i2))
            # same-word pairs: two DISTINCT items sharing the same word
            by_word = defaultdict(list)
            for i in pres_idx:
                if phon_cache.get(word[i]) is not None:
                    by_word[word[i]].append(int(i))
            word_list = [w for w, v in by_word.items() if len(v) >= 2]
            same_a, same_b = [], []
            for _ in range(len(diff_a)):
                w = word_list[int(rngp.integers(len(word_list)))]
                i1, i2 = rngp.choice(by_word[w], 2, replace=False)
                same_a.append(int(i1)); same_b.append(int(i2))
            all_a = np.asarray(same_a + diff_a)
            all_b = np.asarray(same_a + diff_b)
            y = np.asarray([1] * len(same_a) + [0] * len(diff_a))
            pa = np.asarray([pos_map[int(i)] for i in all_a])
            pb = np.asarray([pos_map[int(i)] for i in all_b])
            ep: dict = {"n_same": len(same_a), "n_diff": len(diff_a)}
            for fs in win_sets + GLOBAL_SETS:
                ep[fs] = pair_difference_probe(Xa_pool[fs][pa], Xa_pool[fs][pb], y)
            ed_pairs[f"ed{K}"] = ep
        results["ed_pair_same_vs_diff"] = ed_pairs

        # ---- 4. phoneme/syllable identity (multi-label decode) --------------
        # Labels: presence of each phoneme symbol in the item's query word.
        # Only meaningful for present+nearmiss items (query word is spoken);
        # absent items have a query word too but no audio -> exclude.
        phn_mask = cls != "absent"
        # use the SPOKEN word: present -> word; nearmiss -> nm_word
        spoken = np.asarray([word[i] if cls[i] == "present" else nm_word[i]
                             for i in range(len(cls))])
        sym_count = Counter()
        for w in spoken[phn_mask]:
            p = phon_cache.get(w)
            if p is None:
                try:
                    p = list(_g2p(w))
                    phon_cache[w] = p
                except Exception:
                    continue
            sym_count.update(p)
        symbols = [s for s, c in sym_count.most_common() if c >= 30]
        phn_mask_idx = np.where(phn_mask)[0]
        Y = np.zeros((len(phn_mask_idx), len(symbols)), dtype=int)
        for r, i in enumerate(phn_mask_idx):
            p = phon_cache.get(spoken[i])
            if p is None:
                continue
            for s_pos, s in enumerate(symbols):
                if s in p:
                    Y[r, s_pos] = 1
        phn_res: dict = {}
        for fs in ("win_L4", "utt_L4"):
            phn_res[fs] = probe_multilabel(F_set(fs)[phn_mask_idx], Y)
        results["phoneme_identity"] = phn_res

    # ---- 5. context decodability ----------------------------------------
    # The gate item's `text` is the BACKGROUND transcript (the inserted
    # hotword never appears in it -- verified 0/600). Context capture is
    # therefore probed as: can the representation be decoded for the
    # surrounding linguistic content?
    ctx_res: dict = {}
    # (a) background-word identity: multi-label decode of frequent
    # background words (count >= 30 across the 1800 items) from the
    # utterance / out-of-window context pools.
    text_list = [str(t).lower() for t in meta.get("text", [""] * len(cls))]
    bg_word_counts = Counter()
    for t in text_list:
        bg_word_counts.update(w for w in t.split() if w)
    bg_words = [w for w, c in bg_word_counts.most_common() if c >= 30]
    if bg_words and not quick:
        bg_idx = {w: i for i, w in enumerate(bg_words)}
        Ybg = np.zeros((len(cls), len(bg_words)), dtype=int)
        for r_i, t in enumerate(text_list):
            for w in t.split():
                j = bg_idx.get(w)
                if j is not None:
                    Ybg[r_i, j] = 1
        for fs in ("utt_L4", "ctx_L4", "win_L4"):
            ctx_res.setdefault("bg_word_identity", {})[fs] = \
                probe_multilabel(F_set(fs), Ybg)
    # (b) background text word count: regression + median split
    for fs in ("utt_L4", "ctx_L4"):
        ctx_res.setdefault("text_nwords", {})[fs] = \
            probe_regression(F_set(fs), text_nw.astype(float))
    # (c) presence leakage into the out-of-window context pool
    ctx_res.setdefault("ctx_presence_leak", {})["ctx_L4"] = \
        probe_binary(F_set("ctx_L4"), presence)
    # (d) segment identity: only segments with >= 4 items (the gate
    # segments are mostly singletons -- 1035 unique over 1800 items --
    # so this is a coarse channel-mixture probe, skipped when sparse).
    seg_counts = Counter(seg.tolist())
    top_segs = [s for s, c in seg_counts.most_common(40) if c >= 4]
    if top_segs and not quick:
        seg_idx = {s: i for i, s in enumerate(top_segs)}
        keep = np.asarray([seg[i] in seg_idx for i in range(len(seg))])
        y_seg = np.asarray([seg_idx[seg[i]] for i in range(len(seg)) if keep[i]])
        for fs in ("utt_L4", "ctx_L4"):
            ctx_res.setdefault("seg_identity", {})[fs] = \
                probe_multiclass(F_set(fs)[keep], y_seg)
    results["context"] = ctx_res

    # ---- 5b. word identity (multiclass, present items only) -------------
    # Clean alternative to the pair probe: can the window pool decode WHICH
    # of the present-gate words is spoken? No TTS-render confound (every
    # item is a distinct insertion; classes are the words themselves).
    word_res: dict = {}
    pres_w = np.where(cls == "present")[0]
    uniq_w = sorted(set(word[pres_w].tolist()))
    if len(uniq_w) >= 8:
        w_idx = {w: i for i, w in enumerate(uniq_w)}
        y_w = np.asarray([w_idx[word[i]] for i in pres_w])
        for fs in ("win_L4", "utt_L4"):
            word_res[fs] = probe_multiclass(F_set(fs)[pres_w], y_w)
    results["word_identity"] = word_res

    # ---- 6. nuisance: speaker / backend / snr proxy ----------------------
    nuis: dict = {}
    speakers_idx = {s: i for i, s in enumerate(speakers)}
    y_spk = np.asarray([speakers_idx[v] for v in voice.tolist()])
    for fs in win_sets + GLOBAL_SETS:
        nuis.setdefault("speaker_5class", {})[fs] = \
            probe_multiclass(F_set(fs), y_spk)
    # holdout-vs-train binary (cross_tts flag == holdout voice)
    for fs in ("utt_L4", "ctx_L4", "win_L4"):
        nuis.setdefault("speaker_holdout_binary", {})[fs] = \
            probe_binary(F_set(fs), cross.astype(int))
    if lang == "zh":
        backend = np.asarray([0 if str(v).startswith("piper:") else 1
                              for v in voice.tolist()])
        for fs in ("utt_L4", "ctx_L4", "win_L4"):
            nuis.setdefault("backend_binary", {})[fs] = \
                probe_binary(F_set(fs), backend)
    else:
        nuis["backend_binary"] = {"note": "EN gate is all-piper; backend probe n/a"}
    snr_proxy = feats["noise_p10"]
    for fs in ("utt_L4", "ctx_L4", "win_L4"):
        nuis.setdefault("snr_proxy", {})[fs] = \
            probe_regression(F_set(fs), snr_proxy.astype(float))
    results["nuisance"] = nuis

    # ---- 7. headline: captured vs leakage gap ----------------------------
    def _auc(d, *path):
        for p in path:
            d = d.get(p, {}) if isinstance(d, dict) else {}
        return d.get("test_auc") if isinstance(d, dict) else None

    captured = {
        "presence_rest_winL4": _auc(results["presence_rest"], "win_L4"),
        "gate_ed2_winL4": _auc(results["gate_nearmiss_ed"], "ed2", "win_L4"),
        "phoneme_id_mean_winL4": (results.get("phoneme_identity", {}).get("win_L4") or {}).get("mean_auc"),
        "bg_word_ctx_L4": (results.get("context", {}).get("bg_word_identity", {}).get("ctx_L4") or {}).get("mean_auc"),
        "word_id_acc_winL4": (results.get("word_identity", {}).get("win_L4") or {}).get("accuracy"),
    }
    captured = {k: v for k, v in captured.items() if v is not None}
    leaked = {
        "speaker_5class_acc_winL4": (nuis["speaker_5class"]["win_L4"] or {}).get("accuracy"),
        "speaker_holdout_auc_uttL4": _auc(nuis["speaker_holdout_binary"], "utt_L4"),
        "snr_rho_uttL4": (nuis["snr_proxy"]["utt_L4"] or {}).get("spearman_rho_test"),
    }
    if "backend_binary" in nuis and isinstance(nuis["backend_binary"], dict):
        leaked["backend_auc_uttL4"] = _auc(nuis["backend_binary"], "utt_L4")
    leaked = {k: v for k, v in leaked.items() if v is not None}
    results["headline"] = {"captured": captured, "leaked": leaked}

    # ---- 8. gate-score leakage per voice (reuse saved disc_logit/s) ------
    score_leak: dict = {}
    disc = feats.get("disc_logit")
    s_arr = feats.get("s")
    if disc is not None and np.isfinite(disc).all():
        lab = presence
        for v in speakers:
            m = voice == v
            if m.sum() < 50 or len(np.unique(lab[m])) < 2:
                continue
            score_leak.setdefault("disc_auc_by_voice", {})[v] = \
                round(float(roc_auc(disc[m], lab[m])), 4)
        if len(np.unique(lab[~cross])) == 2:
            score_leak["disc_auc_train_voices"] = round(float(roc_auc(disc[~cross], lab[~cross])), 4)
        if len(np.unique(lab[cross])) == 2:
            score_leak["disc_auc_cross_tts"] = round(float(roc_auc(disc[cross], lab[cross])), 4)
        # does the score's positive/negative balance shift by voice? (FPR proxy)
        if s_arr is not None:
            for v in speakers:
                m = voice == v
                score_leak.setdefault("mean_s_by_voice", {})[v] = \
                    round(float(s_arr[m].mean()), 4)
    results["gate_score_voice_leakage"] = score_leak

    report["results"] = results
    out_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(out_dir / f"d3_probe_battery_{name}.json", report)
    return report


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", required=True,
                        help="path to d3_extract_<name>.npz")
    parser.add_argument("--name", required=True)
    parser.add_argument("--lang", choices=["en", "zh"], required=True)
    parser.add_argument("--output-dir",
                        default=str(common.OUT_DIR / "d3_representation"))
    parser.add_argument("--quick", action="store_true",
                        help="skip ED-pair/phoneme/seg-identity sections "
                             "(for anchor-variant comparisons)")
    args = parser.parse_args()
    feats, meta = load_extract(Path(args.extract))
    report = run_battery(feats, meta, args.lang, args.name, Path(args.output_dir),
                         quick=args.quick)
    # compact summary print
    r = report["results"]
    print("=" * 78)
    print(f"D3.1 PROBE BATTERY — {args.name} ({args.lang})")
    print("=" * 78)
    print("\n-- presence (present vs rest): test AUC by feature set --")
    for fs, v in r["presence_rest"].items():
        cs = (v.get("slice_cross_tts") or {}).get("test_auc")
        tv = (v.get("slice_train_voices") or {}).get("test_auc")
        print(f"  {fs:10s} test={v.get('test_auc')}  train={v.get('train_auc')}  "
              f"CI={v.get('ci95')}  perm={v.get('perm_mean')}  "
              f"cross_slice={cs}  train_voices={tv}")
    print("\n-- gate near-miss ED strata (win_L4) --")
    for sname, d in r["gate_nearmiss_ed"].items():
        if isinstance(d, dict) and "win_L4" in d:
            print(f"  {sname:8s} n={d['win_L4'].get('n'):>4}  "
                  f"test={d['win_L4'].get('test_auc')}  perm={d['win_L4'].get('perm_mean')}")
    print("\n-- speaker 5-class (accuracy / macro OvR AUC) --")
    for fs, v in r["nuisance"]["speaker_5class"].items():
        print(f"  {fs:10s} acc={v.get('accuracy')}  chance={v.get('chance')}  "
              f"macro_ovr={v.get('macro_ovr_auc')}  perm_acc={v.get('perm_acc_mean')}")
    print("\n-- headline --")
    print(json.dumps(r["headline"], indent=1))
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())