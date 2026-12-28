"""WS-B follow-up wave (Agent C) -- shared extraction / head / eval machinery.

Serves the six follow-up tasks pre-registered in docs/WSB_FOLLOWUP_NOTES.md:
  1 mid-layer readout   2 per-voice calibration   3 nuisance-subspace
  projection            4 hard near-miss negatives (head-only phase)
  5 GRL speaker-invariance (separate script)      6 contrast (separate script)

Conventions (mirror d3_extract.py / scoring.py):
- Frozen-checkpoint extraction: layer-wise clean encoder pass + the exact
  score() disc-head blocks. Per-layer window pools are TRUNCATION-AWARE:
  score() pools clean latents over [s, s+win_len) with win_len = min
  candidate-window length across the batch, so the final-layer pool here
  reproduces score()'s z_w_pooled (sanity-checked in-script, expected
  max|diff| ~1e-6).
- The train-split production pass reproduces build_training_batches
  (include_negatives=True, seed 20261221) EXACTLY -- same record order,
  shuffle, per-chunk negative-window RNG and collate RNG -- so the saved
  `s` values are the production ones. The near-miss-anchor pass (task 4)
  uses its own deterministic order (RUN_SEED+70000) and batch 32.
- Disc-head retrain protocol (tasks 1/3/4, shared): production head
  architecture (Linear(d_model+3*d_out -> disc_hidden), ReLU, Linear(->1)),
  raw (unstandardized) states, Adam lr 1e-3 wd 1e-4, batch 256, 100
  epochs, seed 0. This is an MLP retrain on FROZEN encoder states -- not a
  joint encoder retrain; the final-layer variant is the in-protocol
  baseline for every comparison.

GPU discipline: extraction = frozen-encoder inference (light class, <=10GB);
head training runs on cached states (CPU). Check nvidia-smi/ps before any
GPU work (project rule).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import DATA_DIR, OUT_DIR, SAMPLE_RATE, log

HOP = 160
RUN_SEED = 20261221  # production seed (p1 recipe)

# Registry: follow-up name -> (lang, size, checkpoint path).
# d3 npz name mapping for the existing B extractions (probe-swap task).
CHECKPOINTS = {
    "en_p1": dict(lang="en", size="S",
                  ckpt="outputs/experiments/verifier_p1_improved/checkpoint.pt",
                  d3_npz="d3_extract_en_p1.npz"),
    "zh_p1": dict(lang="zh", size="S",
                  ckpt="outputs/experiments/verifier_zh_p1/checkpoint.pt",
                  d3_npz="d3_extract_zh_p1.npz"),
    "scale_s21": dict(lang="zh", size="S",
                      ckpt="outputs/experiments/verifier_scale_s__random__s20261221/checkpoint.pt",
                      d3_npz="d3_extract_scale_s_zh_random.npz"),
    "scale_m21": dict(lang="zh", size="M",
                      ckpt="outputs/experiments/verifier_scale_m__random__s20261221/checkpoint.pt",
                      d3_npz="d3_extract_scale_m_zh_random_m21.npz"),
    "scale_l21": dict(lang="zh", size="L",
                      ckpt="outputs/experiments/verifier_scale_l__random__s20261221/checkpoint.pt",
                      d3_npz="d3_extract_scale_l21_zh_random.npz"),
}

FOLLOWUP_DIR = OUT_DIR / "wsb_followup"


# --------------------------------------------------------------------------
# language assets (mirror d3_extract.setup_lang)
# --------------------------------------------------------------------------

def setup_lang(lang: str):
    """Return (g2p, phoneme_vocab, char_vocab, ms_per_phoneme) for lang."""
    from train_verifier_exp import EXP_CONFIG, build_exp_vocab

    if lang == "en":
        from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

        cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
        g2p = make_en_g2p(cmu)
        vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
        phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
        ms = (60.0, 80.0)
    elif lang == "zh":
        import zh_lang
        from train_verifier_zh import build_zh_vocab

        g2p = zh_lang.zh_g2p
        vocab = common.read_json(DATA_DIR / "vocab" / "vocab_zh_nm.json")
        phoneme_vocab, char_vocab = build_zh_vocab(vocab)
        ms = zh_lang.ZH_MS_PER_SYLLABLE
    else:
        raise ValueError(f"unknown lang {lang}")
    return g2p, phoneme_vocab, char_vocab, ms


def load_vocab_distractors(lang: str) -> list[str]:
    """nm_fallback list exactly as the production trainers pass it."""
    name = "vocab.json" if lang == "en" else "vocab_zh_nm.json"
    return common.read_json(DATA_DIR / "vocab" / name)["distractors"]


def load_model(name: str, device: str):
    """Load a registered checkpoint into a VerifierModel (eval mode)."""
    from jepa_bias.training.train_verifier import VerifierConfig, load_checkpoint

    spec = CHECKPOINTS[name]
    lang = spec["lang"]
    g2p, phoneme_vocab, char_vocab, _ = setup_lang(lang)
    ckpt = Path(spec["ckpt"])
    blob_cfg = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
    vcfg = VerifierConfig(**blob_cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(ckpt, vcfg, device=device)
    return model, vcfg, lang


def layer_keys(n_layers: int) -> list[str]:
    """['embed', 'L1', ..., 'L{n_layers}'] -- d3_extract naming."""
    return ["embed"] + [f"L{i}" for i in range(1, n_layers + 1)]


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------

def _clean_layer_pass(enc, mel: torch.Tensor) -> list[torch.Tensor]:
    """Layer-by-layer clean encoder pass (mirrors d3_extract / JEPAEncoder)."""
    x = enc.patch(mel).transpose(1, 2)
    x = enc.pos(x)
    outs = [x]
    for layer in enc.encoder.layers:
        x = layer(x)
        outs.append(x)
    return outs


def _win_len_from_batch(batch: dict) -> int:
    """score()'s win_len: min length over candidate + control spans."""
    all_spans = [c + k for c, k in
                 zip(batch["candidate_spans"], batch["control_spans"])]
    all_lens = [e - s for spans in all_spans for (s, e) in spans]
    return max(1, min(all_lens)) if all_lens else 1


def _pool_per_layer(layer_outs: list[torch.Tensor], batch: dict) -> dict[str, np.ndarray]:
    """Truncation-aware per-layer window pools for one batch.

    z_L[j] = mean of layer-L clean states over [s, s+win_len) where s is the
    candidate span start of item j and win_len is score()'s batch-min window
    length (identical construction to score()'s z_w_pooled at L=final).
    """
    win_len = _win_len_from_batch(batch)
    out: dict[str, np.ndarray] = {}
    for li, lo in enumerate(layer_outs):
        key = layer_keys(len(layer_outs) - 1)[li]
        pools = np.stack([
            lo[j, batch["candidate_spans"][j][0][0]:
                     batch["candidate_spans"][j][0][0] + win_len, :]
            .mean(dim=0).cpu().numpy()
            for j in range(batch["mel"].shape[0])
        ])
        out[key] = pools.astype(np.float32)
    return out


def extract(name: str, out_dir: Path, batch_size: int = 32) -> dict:
    """Extract train (production-faithful + nm-anchor) and gate features.

    Args:
        name: registered checkpoint name (CHECKPOINTS).
        out_dir: destination directory (wsb_extract_<name>_{train,gate}.npz).
        batch_size: collate batch size for the gate / nm passes (the
            production train pass mirrors production batch 8).

    Returns:
        Summary dict (counts + sanity max|diff| z_final vs score() target).
    """
    from jepa_bias.data.insertion import (build_training_batch,
                                          collate_scoring_batch,
                                          sample_negative_span_s)
    from jepa_bias.data.insertion import InsertionResult, Occurrence

    spec = CHECKPOINTS[name]
    lang = spec["lang"]
    device, gpu_name = common.get_device()
    log(f"[extract {name}] device={gpu_name} lang={lang}")
    model, vcfg, _ = load_model(name, device)
    model.eval()
    enc = model.encoder
    n_layers = vcfg.n_layers
    lkeys = layer_keys(n_layers)
    g2p, phoneme_vocab, char_vocab, ms = setup_lang(lang)
    frontend = scoring.make_frontend()
    distractors = load_vocab_distractors(lang)

    if lang == "en":
        train_waves, train_items = scoring.load_set("train")
        gate_waves, gate_items = scoring.load_set("gate")
    else:
        train_waves, train_items = scoring.load_set("train", root=DATA_DIR / "inserted_zh")
        gate_waves, gate_items = scoring.load_set("gate", root=DATA_DIR / "inserted_zh")

    def _score_and_pass(batch):
        """score() blocks + layer-wise clean pools for one collated batch."""
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            out = model.score(
                batch["mel"], batch["candidate_spans"], batch["control_spans"],
                batch["phoneme_ids"], batch["char_ids"],
                batch["nm_phoneme_ids"], batch["nm_char_ids"],
            )
            layer_outs = _clean_layer_pass(enc, batch["mel"])
        return out, _pool_per_layer(layer_outs, batch)

    # ---- pass 1: production train records (exact build_training_batches
    # reproduction, include_negatives=True, seed RUN_SEED, batch 8) --------
    records = []
    for i, it in enumerate(train_items):
        if it.get("inserted") and it.get("pos_span_s") and it.get("word"):
            records.append((i, 1))
        elif not it.get("inserted") and it.get("word"):
            records.append((i, 0))
    order = np.random.default_rng(RUN_SEED).permutation(len(records))
    records = [records[int(k)] for k in order]
    bs = 8
    acc = defaultdict(list)
    sanity_diffs = []
    for b in range(0, len(records), bs):
        chunk = records[b:b + bs]
        rng_neg = np.random.default_rng(RUN_SEED + 90000 + b)
        results, words_pos, words_nm, labels = [], [], [], []
        for j, (i, label) in enumerate(chunk):
            it = train_items[i]
            word = it["word"]
            nm = it.get("nm_word")
            if not nm or nm == word:
                nm = distractors[(b + j) % len(distractors)]
            words_pos.append(word)
            words_nm.append(nm)
            labels.append(float(label))
            if label == 1:
                results.append(scoring.rebuild_result(train_waves[i], it))
            else:
                s_s, e_s = sample_negative_span_s(
                    len(train_waves[i]), word, g2p, hop=HOP,
                    sample_rate=SAMPLE_RATE, rng=rng_neg, ms_per_phoneme=ms)
                results.append(InsertionResult(
                    audio=np.asarray(train_waves[i], dtype=np.float32),
                    occurrences=[Occurrence(word=word, start_s=s_s,
                                            end_s=e_s, kind="pos")]))
        batch = build_training_batch(
            results=results, frontend=frontend, words_pos=words_pos,
            words_nm=words_nm, phoneme_vocab=phoneme_vocab,
            char_vocab=char_vocab, control_windows=vcfg.control_windows,
            ms_per_phoneme=ms, hop=HOP, sample_rate=SAMPLE_RATE,
            rng=np.random.default_rng(RUN_SEED + 500 + b), g2p_fn=g2p)
        out, pools = _score_and_pass(batch)
        # sanity: final-layer pool == score()'s z_w (target pool)
        z_final = pools[lkeys[-1]]
        z_ref = out["target"].mean(dim=1).cpu().numpy()
        sanity_diffs.append(float(np.abs(z_final - z_ref).max()))
        win_len = _win_len_from_batch(batch)
        for j in range(len(chunk)):
            i, label = chunk[j]
            for k in lkeys:
                acc[f"tr_{k}"].append(pools[k][j])
            acc["tr_eh_pos"].append(out["e_h_pos"][j].cpu().numpy())
            acc["tr_eh_nm"].append(out["neg_embs"][j, 0].cpu().numpy())
            acc["tr_s"].append(float(out["s"][j]))
            if "disc_logit" in out:
                acc["tr_disc"].append(float(out["disc_logit"][j]))
            acc["tr_label"].append(label)
            acc["tr_idx"].append(i)
            acc["tr_cand_s"].append(batch["candidate_spans"][j][0][0])
            acc["tr_win"].append(win_len)
        if (b // bs + 1) % 50 == 0 or b + bs >= len(records):
            log(f"[extract {name}] train prod batch {b // bs + 1}"
                f"/{(len(records) + bs - 1) // bs}")

    # ---- pass 2: near-miss anchors (task-4 hard-nm records) --------------
    nm_items = [i for i, it in enumerate(train_items)
                if it.get("inserted") and it.get("nm_word")
                and it.get("nm_span_s") is not None]
    nm_order = np.random.default_rng(RUN_SEED + 70000).permutation(len(nm_items))
    nm_items = [nm_items[int(k)] for k in nm_order]
    acc_nm = defaultdict(list)
    for b in range(0, len(nm_items), batch_size):
        chunk = nm_items[b:b + batch_size]
        spans_s = [(float(train_items[i]["nm_span_s"]), 0.0) for i in chunk]
        words = [train_items[i]["word"] for i in chunk]
        nms = [train_items[i]["nm_word"] for i in chunk]
        batch = collate_scoring_batch(
            waveforms=[train_waves[i] for i in chunk],
            candidate_spans_s=spans_s, candidate_words=words, nm_words=nms,
            frontend=frontend, phoneme_vocab=phoneme_vocab,
            char_vocab=char_vocab, control_windows=vcfg.control_windows,
            ms_per_phoneme=ms, hop=HOP, sample_rate=SAMPLE_RATE,
            rng=np.random.default_rng(RUN_SEED + 70100 + b), g2p_fn=g2p)
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            layer_outs = _clean_layer_pass(enc, batch["mel"])
        pools = _pool_per_layer(layer_outs, batch)
        for j, i in enumerate(chunk):
            for k in lkeys:
                acc_nm[f"nm_{k}"].append(pools[k][j])
            acc_nm["nm_idx"].append(i)
            acc_nm["nm_cand_s"].append(batch["candidate_spans"][j][0][0])
        if (b // batch_size + 1) % 20 == 0 or b + batch_size >= len(nm_items):
            log(f"[extract {name}] nm-anchor batch {b // batch_size + 1}"
                f"/{(len(nm_items) + batch_size - 1) // batch_size}")

    # ---- pass 3: gate (d3_extract protocol: batch 32, rng 11+77+b) -------
    acc_g = defaultdict(list)
    n = len(gate_waves)
    for b in range(0, n, batch_size):
        chunk = list(range(b, min(b + batch_size, n)))
        rng = np.random.default_rng(11 + 77 + b)
        batch = collate_scoring_batch(
            waveforms=[gate_waves[i] for i in chunk],
            candidate_spans_s=[gate_items[i]["span_s"] for i in chunk],
            candidate_words=[gate_items[i]["word"] for i in chunk],
            nm_words=[gate_items[i].get("nm_word") for i in chunk],
            frontend=frontend, phoneme_vocab=phoneme_vocab,
            char_vocab=char_vocab, control_windows=vcfg.control_windows,
            ms_per_phoneme=ms, hop=HOP, sample_rate=SAMPLE_RATE,
            rng=rng, g2p_fn=g2p)
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            out = model.score(
                batch["mel"], batch["candidate_spans"], batch["control_spans"],
                batch["phoneme_ids"], batch["char_ids"],
                batch["nm_phoneme_ids"], batch["nm_char_ids"])
            layer_outs = _clean_layer_pass(enc, batch["mel"])
        pools = _pool_per_layer(layer_outs, batch)
        for j, i in enumerate(chunk):
            for k in lkeys:
                acc_g[f"g_{k}"].append(pools[k][j])
            acc_g["g_eh_pos"].append(out["e_h_pos"][j].cpu().numpy())
            acc_g["g_eh_nm"].append(out["neg_embs"][j, 0].cpu().numpy())
            acc_g["g_s"].append(float(out["s"][j]))
            if "disc_logit" in out:
                acc_g["g_disc"].append(float(out["disc_logit"][j]))
            acc_g["g_cand_s"].append(batch["candidate_spans"][j][0][0])
    log(f"[extract {name}] gate done; sanity max|z_final - score_target|="
        f"{max(sanity_diffs):.2e}")

    out_dir.mkdir(parents=True, exist_ok=True)
    feats = {k: np.stack(v) for k, v in acc.items() if k != "tr_label"}
    feats["prod_label"] = np.asarray(acc["tr_label"], dtype=np.int64)
    np.savez_compressed(out_dir / f"wsb_extract_{name}_train.npz", **feats)
    feats_nm = {k: np.stack(v) for k, v in acc_nm.items()}
    np.savez_compressed(out_dir / f"wsb_extract_{name}_train_nm.npz", **feats_nm)
    feats_g = {k: np.stack(v) for k, v in acc_g.items()}
    np.savez_compressed(out_dir / f"wsb_extract_{name}_gate.npz", **feats_g)
    meta_g = {
        "idx": list(range(n)),
        "cls": [it["class"] for it in gate_items],
        "voice": [it.get("voice") or "" for it in gate_items],
        "cross_tts": [bool(it.get("cross_tts", False)) for it in gate_items],
        "word": [it["word"] for it in gate_items],
        "nm_word": [it.get("nm_word") or "" for it in gate_items],
    }
    meta_t = {
        "idx": [int(i) for i in acc["tr_idx"]],
        "label": [int(x) for x in acc["tr_label"]],
        "voice": [train_items[i].get("voice") or "" for i in acc["tr_idx"]],
        "inserted": [bool(train_items[i].get("inserted")) for i in acc["tr_idx"]],
        "word": [train_items[i]["word"] for i in acc["tr_idx"]],
        "nm_word": [train_items[i].get("nm_word") or "" for i in acc["tr_idx"]],
        "nm_span_s": [train_items[i].get("nm_span_s") for i in acc["tr_idx"]],
    }
    meta_nm = {
        "idx": [int(i) for i in acc_nm["nm_idx"]],
        "voice": [train_items[i].get("voice") or "" for i in acc_nm["nm_idx"]],
        "word": [train_items[i]["word"] for i in acc_nm["nm_idx"]],
        "nm_word": [train_items[i]["nm_word"] for i in acc_nm["nm_idx"]],
    }
    common.write_json(out_dir / f"wsb_extract_{name}_train_meta.json", meta_t)
    common.write_json(out_dir / f"wsb_extract_{name}_train_nm_meta.json", meta_nm)
    common.write_json(out_dir / f"wsb_extract_{name}_gate_meta.json", meta_g)
    summary = {
        "name": name, "lang": lang, "size": spec["size"],
        "n_layers": n_layers, "layer_keys": lkeys,
        "n_train_prod": len(records), "n_train_nm": len(nm_items),
        "n_gate": n, "sanity_max_abs_zfinal_vs_target": max(sanity_diffs),
    }
    common.write_json(out_dir / f"wsb_extract_{name}_summary.json", summary)
    return summary


# --------------------------------------------------------------------------
# disc-head retrain protocol (tasks 1/3/4 shared; frozen encoder states)
# --------------------------------------------------------------------------

def head_input(z: np.ndarray, epos: np.ndarray, enm: np.ndarray) -> torch.Tensor:
    """Production disc-head input construction: [z, e_pos, e_nm, diff]."""
    zt = torch.as_tensor(z, dtype=torch.float32)
    ep = torch.as_tensor(epos, dtype=torch.float32)
    en = torch.as_tensor(enm, dtype=torch.float32)
    return torch.cat([zt, ep, en, ep - en], dim=-1)


def build_head(d_model: int, d_out: int = 256, hidden: int = 256) -> nn.Sequential:
    """Production disc-head architecture (VerifierModel.disc_head)."""
    return nn.Sequential(
        nn.Linear(d_model + 3 * d_out, hidden), nn.ReLU(),
        nn.Linear(hidden, 1),
    )


def train_head(X: torch.Tensor, y: torch.Tensor, d_model: int,
               seed: int = 0, epochs: int = 100, batch_size: int = 256,
               lr: float = 1e-3, wd: float = 1e-4,
               device: str = "cpu") -> tuple[nn.Sequential, dict]:
    """Retrain a disc head on cached frozen-encoder states (pre-registered).

    Args:
        X: (N, d_model+3*d_out) head inputs (raw, unstandardized).
        y: (N,) float 0/1 presence labels.
        d_model: encoder width (head input dim follows).
        seed: init + shuffle seed.
        epochs/batch_size/lr/wd: pre-registered protocol constants.

    Returns:
        (trained head, history dict with per-epoch loss + train AUC).
    """
    from jepa_bias.eval.verifier_eval import roc_auc

    torch.manual_seed(seed)
    head = build_head(d_model).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    X = X.to(device)
    y = y.to(device)
    n = X.shape[0]
    hist = {"loss": [], "train_auc": []}
    for ep in range(epochs):
        perm = np.random.default_rng(seed + 1000 + ep).permutation(n)
        ep_losses = []
        for b in range(0, n, batch_size):
            idx = perm[b:b + batch_size]
            opt.zero_grad(set_to_none=True)
            logit = head(X[idx]).squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y[idx])
            loss.backward()
            opt.step()
            ep_losses.append(float(loss))
        hist["loss"].append(float(np.mean(ep_losses)))
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                p = torch.sigmoid(head(X).squeeze(-1)).cpu().numpy()
            hist["train_auc"].append({"epoch": ep + 1,
                                      "auc": float(roc_auc(p, y.cpu().numpy()))})
    return head, hist


@torch.no_grad()
def head_logits(head: nn.Sequential, z: np.ndarray, epos: np.ndarray,
                enm: np.ndarray) -> np.ndarray:
    """Disc-head logits for cached blocks."""
    X = head_input(z, epos, enm)
    return head(X).squeeze(-1).cpu().numpy()


# --------------------------------------------------------------------------
# gate evaluation helpers (shared by tasks 1/3/4)
# --------------------------------------------------------------------------

def gate_metrics(scores: np.ndarray, cls: np.ndarray, voice: np.ndarray,
                 cross: np.ndarray) -> dict:
    """AUC family + operating points for a gate score array.

    Args:
        scores: (1800,) gate scores (higher = more present).
        cls: per-item class strings (present/absent/nearmiss).
        voice: per-item voice strings.
        cross: per-item cross-TTS holdout flags.

    Returns:
        Dict: p-vs-rest / p-vs-nearmiss AUC (+ voice slices), FPR@95TPR,
        separation, per-voice AUCs.
    """
    from jepa_bias.eval.verifier_eval import (fpr_at_tpr, roc_auc,
                                              score_separation)

    presence = (cls == "present").astype(int)
    pm = np.isin(cls, ["present", "nearmiss"])
    out = {
        "n": int(len(scores)),
        "p_vs_rest_auc": round(float(roc_auc(scores, presence)), 4),
        "p_vs_rest_fpr_at_95tpr": round(float(fpr_at_tpr(scores, presence, 0.95)), 4),
        "separation": round(float(score_separation(scores[presence == 1],
                                                   scores[presence == 0])), 4),
    }
    if pm.sum() and len(np.unique(presence[pm])) == 2:
        out["p_vs_nearmiss_auc"] = round(
            float(roc_auc(scores[pm], presence[pm])), 4)
    cross = cross.astype(bool)
    if len(np.unique(presence[~cross])) == 2:
        out["p_vs_rest_train_voices"] = round(
            float(roc_auc(scores[~cross], presence[~cross])), 4)
    if len(np.unique(presence[cross])) == 2:
        out["p_vs_rest_cross_tts"] = round(
            float(roc_auc(scores[cross], presence[cross])), 4)
    per_voice = {}
    for v in sorted(set(voice.tolist())):
        m = voice == v
        if m.sum() >= 50 and len(np.unique(presence[m])) == 2:
            per_voice[v] = round(float(roc_auc(scores[m], presence[m])), 4)
    out["per_voice_auc"] = per_voice
    return out


def load_wsb_extract(name: str, split: str, out_dir: Path | None = None):
    """Load wsb_extract_<name>_<split>.npz + meta json."""
    out_dir = Path(out_dir) if out_dir else FOLLOWUP_DIR
    z = np.load(out_dir / f"wsb_extract_{name}_{split}.npz")
    feats = {k: z[k] for k in z.files}
    meta_path = out_dir / f"wsb_extract_{name}_{split}_meta.json"
    meta = common.read_json(meta_path) if meta_path.exists() else {}
    return feats, meta


def gpu_guard(min_free_gb: float = 0.0) -> None:
    """Project GPU rule: fail fast when GPU1 usage is above the light class.

    Args:
        min_free_gb: extra headroom required beyond the 10GB light class.

    Raises:
        RuntimeError: when used memory >= 60GB (light-probe ceiling).
    """
    import subprocess

    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total",
         "--format=csv,noheader,nounits", "-i", "1"],
        capture_output=True, text=True, check=False)
    if out.returncode != 0:
        log(f"[gpu_guard] nvidia-smi failed: {out.stderr.strip()}")
        return
    used, total = [float(x) for x in out.stdout.strip().split(",")]
    log(f"[gpu_guard] GPU1 used={used / 1024:.1f}GB/{total / 1024:.1f}GB")
    if used / 1024 >= 60.0 - min_free_gb:
        raise RuntimeError(
            f"GPU1 used {used / 1024:.1f}GB >= 60GB light-class ceiling; "
            "defer GPU work (project rule)")


def main() -> int:
    """Standalone extraction CLI: wsb_followup_common.py --name en_p1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=sorted(CHECKPOINTS))
    parser.add_argument("--output-dir", default=str(FOLLOWUP_DIR))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    gpu_guard()
    summary = extract(args.name, Path(args.output_dir),
                      batch_size=args.batch_size)
    log(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())