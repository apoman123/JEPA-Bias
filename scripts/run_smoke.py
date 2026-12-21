"""One-command Gate-0-style smoke run for PreVer-Bias (proposal §12.0).

Pipeline exercised end to end on synthetic audio (CPU-only, deterministic):

    corpus prep -> TTS-style insertion -> tiny verifier training
    -> Mode A/B scoring -> isotonic calibration + target-FPR gate
    -> sparse-mask logits fusion into a mock frozen ASR -> metric report

Writes ``outputs/smoke_report.json`` and exits 0 on PASS, 1 on FAIL.
Config: ``configs/smoke.yaml``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.data.gmm import DiagonalGMM
from prever_bias.data.hotwords import build_near_miss_pairs
from prever_bias.data.insertion import (
    InsertionPipeline,
    SyntheticTTSBackend,
    build_training_batch,
    collate_scoring_batch,
    make_synthetic_hotwords,
)
from prever_bias.data.synthetic import make_synthetic_background
from prever_bias.eval.attribution import spearman
from prever_bias.eval.cbias_harness import ProtocolConfig, Sample, run_protocol
from prever_bias.eval.verifier_eval import ece, fpr_at_tpr, roc_auc, score_separation
from prever_bias.integration.logits_fusion import MockLLMAsr
from prever_bias.models.calibrator import CalibratedGate, GateConfig, PlattCalibrator
from prever_bias.models.text_tower import build_vocab
from prever_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    set_global_seed,
    train_verifier,
)


def load_smoke_config() -> dict:
    """Load configs/smoke.yaml.

    Returns:
        Parsed config dict.
    """
    path = REPO_ROOT / "configs" / "smoke.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_corpus(cfg: dict) -> dict:
    """Build synthetic train/val corpora with inserted hotwords.

    Args:
        cfg: Smoke config dict.

    Returns:
        Dict with words, nm_map, vocabularies, train items (result, word),
        val positives/negatives (result, word, span_s or None), pipeline meta.
    """
    seed = int(cfg["seed"])
    cc = cfg["synthetic_corpus"]
    sr = int(cc["sample_rate"])
    words = make_synthetic_hotwords(int(cc["n_hotwords"]), rng=np.random.default_rng(seed + 1))
    nm_pairs = build_near_miss_pairs(
        words, n_variants=int(cc["n_near_miss_per_word"]), seed=seed + 2
    )
    nm_map = dict(nm_pairs)
    backend = SyntheticTTSBackend(sample_rate=sr, voice_id=f"synthetic-v{seed}")
    pipeline = InsertionPipeline(sample_rate=sr, rng=np.random.default_rng(seed + 3))

    split = max(1, int(len(words) * 0.7))  # disjoint train/val vocabularies (§12.1 step 2)
    train_words, val_words = words[:split], words[split:]

    rng = np.random.default_rng(seed + 4)

    def make_items(word_list, n, seed_offset, insert_rate):
        items = []
        for i in range(n):
            bg = make_synthetic_background(float(cc["segment_seconds"]), sr, seed=seed + seed_offset + i)
            w = word_list[i % len(word_list)] if word_list else None
            if w is not None and rng.uniform() < insert_rate:
                res = pipeline.insert_utterance(bg, w, nm_map.get(w), backend)
                items.append((res, w))
            else:
                res = pipeline.insert_utterance(bg, None, None, backend)
                items.append((res, w))
        return items

    train_items = make_items(train_words, int(cc["n_segments"]) * 2, 100, float(cc["insertion_rate"]))
    val_pos_items = make_items(val_words, max(2, int(cc["n_segments"]) // 2), 500, 1.0)
    val_neg_items = make_items(val_words, max(2, int(cc["n_segments"]) // 2), 900, 0.0)

    all_vocab_words = list(words) + [nm for _w, nm in nm_pairs]
    phoneme_vocab, char_vocab = build_vocab(all_vocab_words)

    return {
        "words": words,
        "train_words": train_words,
        "val_words": val_words,
        "nm_map": nm_map,
        "backend": backend,
        "pipeline": pipeline,
        "sr": sr,
        "train_items": train_items,
        "val_pos_items": val_pos_items,
        "val_neg_items": val_neg_items,
        "phoneme_vocab": phoneme_vocab,
        "char_vocab": char_vocab,
    }


def make_gmm(mel_batch_list, n_components: int, seed: int, max_frames: int = 4000):
    """Fit the anchor GMM on a subsample of training mel frames.

    Args:
        mel_batch_list: List of (B, n_mels, T) mel tensors.
        n_components: GMM component count K.
        seed: RNG seed.
        max_frames: Subsample cap for EM cost.

    Returns:
        Fitted DiagonalGMM.
    """
    frames = np.concatenate([m.numpy().transpose(0, 2, 1).reshape(-1, m.shape[1]) for m in mel_batch_list])
    if len(frames) > max_frames:
        idx = np.random.default_rng(seed).choice(len(frames), max_frames, replace=False)
        frames = frames[idx]
    gmm = DiagonalGMM(n_components=n_components, seed=seed)
    gmm.fit(frames)
    return gmm


def make_gmm_posterior_fn(gmm: DiagonalGMM):
    """Build a callable mapping mel batches to GMM soft posteriors.

    Args:
        gmm: Fitted DiagonalGMM.

    Returns:
        Callable (B, n_mels, T) tensor -> (B, T, K) tensor.
    """

    def fn(mel: torch.Tensor) -> torch.Tensor:
        b, m, t = mel.shape
        frames = mel.detach().cpu().numpy().transpose(0, 2, 1).reshape(-1, m)
        post = gmm.soft_posteriors(frames).reshape(b, t, -1)
        return torch.from_numpy(post.astype(np.float32))

    return fn


def score_validation_set(model, corpus: dict, cfg: dict, frontend, batch_size: int = 1) -> dict:
    """Score val positives/negatives and collect gate labels.

    Args:
        model: Trained VerifierModel (eval mode).
        corpus: build_corpus() output.
        cfg: Smoke config dict.
        frontend: LogMelFrontend.
        batch_size: Scoring batch size.

    Returns:
        Dict with scores, labels, r_a_raws, outcomes-aligned arrays.
    """
    cc = cfg["synthetic_corpus"]
    hop = int(cfg["frontend"]["hop"])
    sr = int(cc["sample_rate"])
    control_k = int(cfg["training"]["control_windows"])
    nm_map = corpus["nm_map"]
    rng = np.random.default_rng(int(cfg["seed"]) + 77)

    scores, labels, r_a_raws = [], [], []
    for items, label in ((corpus["val_pos_items"], 1), (corpus["val_neg_items"], 0)):
        for res, w in items:
            if w is None:
                continue
            nm_w = nm_map.get(w, w)
            if label == 1:
                pos = next((o for o in res.occurrences if o.kind == "pos"), None)
                span_s = (pos.start_s, pos.end_s) if pos else (0.5, 1.0)
            else:
                span_s = (float(rng.uniform(0.5, float(cc["segment_seconds"]) - 1.0)), 0.0)
            batch = collate_scoring_batch(
                waveforms=[res.audio],
                candidate_spans_s=[span_s],
                candidate_words=[w],
                nm_words=[nm_w],
                frontend=frontend,
                phoneme_vocab=corpus["phoneme_vocab"],
                char_vocab=corpus["char_vocab"],
                control_windows=control_k,
                hop=hop,
                sample_rate=sr,
                rng=rng,
            )
            with torch.no_grad():
                out = model(
                    batch["mel"],
                    batch["candidate_spans"],
                    batch["control_spans"],
                    batch["phoneme_ids"],
                    batch["char_ids"],
                    batch["nm_phoneme_ids"],
                    batch["nm_char_ids"],
                )
            scores.append(float(out["s"].item()))
            r_a_raws.append(float(out["r_a_raw"].item()))
            labels.append(label)
    return {
        "scores": np.asarray(scores, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.float64),
        "r_a_raw": np.asarray(r_a_raws, dtype=np.float64),
    }


def build_smoke_batches(cfg: dict, corpus: dict, frontend) -> list:
    """Build training batches from the synthetic corpus.

    Args:
        cfg: Smoke config dict.
        corpus: build_corpus() output.
        frontend: LogMelFrontend.

    Returns:
        List of training batch dicts.
    """
    seed = int(cfg["seed"])
    hop = int(cfg["frontend"]["hop"])
    sr = corpus["sr"]
    control_k = int(cfg["training"]["control_windows"])
    train_pairs = [
        (res, w)
        for res, w in corpus["train_items"]
        if w is not None and any(o.kind == "pos" for o in res.occurrences) and w in corpus["nm_map"]
    ]
    batches = []
    batch_size = 4
    for i in range(0, len(train_pairs), batch_size):
        chunk = train_pairs[i : i + batch_size]
        batches.append(
            build_training_batch(
                results=[res for res, _w in chunk],
                frontend=frontend,
                words_pos=[w for _res, w in chunk],
                words_nm=[corpus["nm_map"][w] for _res, w in chunk],
                phoneme_vocab=corpus["phoneme_vocab"],
                char_vocab=corpus["char_vocab"],
                control_windows=control_k,
                hop=hop,
                sample_rate=sr,
                rng=np.random.default_rng(seed + 500 + i),
            )
        )
    return batches


def fusion_demo() -> dict:
    """Run the fixed mock-ASR fusion mechanism checks (Gate 0 inject->decode).

    Returns:
        Dict with case results and an overall ok flag.
    """
    mock = MockLLMAsr()
    cases = {
        "no_verified_stays_cloud": mock.transcribe(verified_words=[], alpha_gate=0.5, max_len=2)[0] == "cloud",
        "cuda_verified_flips": mock.transcribe(verified_words=["cuda"], alpha_gate=0.5, max_len=2)[0] == "cuda",
        "the_verified_no_flips": mock.transcribe(verified_words=["the"], alpha_gate=0.5, max_len=2)[0] == "cloud",
        "alpha_below_gap_no_flip": mock.transcribe(verified_words=["cuda"], alpha_gate=0.3, max_len=2)[0] == "cloud",
    }
    return {"cases": cases, "ok": all(cases.values())}


def harness_plumbing(corpus: dict) -> dict:
    """Run the cbias-harness scaffold with a trivial deterministic runner.

    Plumbing demonstration only (plumbing_only=True in the report): the
    runner echoes references, so metrics are sanity values, not results.

    Args:
        corpus: build_corpus() output.

    Returns:
        Protocol results dict.
    """
    word = corpus["words"][0]
    samples = [
        Sample(
            audio_id=f"plumb-{i}",
            audio=None,
            reference=["alpha", "beta", word],
            occurrences=[(word, 1, 2)],
            is_anti_context=(i % 2 == 1),
        )
        for i in range(4)
    ]

    def runner(audio, bias_words, seed):  # noqa: ANN001, ANN202 - trivial echo
        del audio, seed
        return ["alpha", "beta"]

    config = ProtocolConfig(
        metrics=["wer", "b_wer", "u_wer", "occurrence_ker"],
        distractor_sweep_n=[0, 3],
        seeds=[0],
    )
    return run_protocol(runner, samples, [word], corpus["words"] + ["distractor-x"], config)


def ablations_plumbing(cfg: dict, corpus: dict, frontend, batches: list, gmm) -> dict:
    """Run a mini ablation matrix through the real tiny pipeline (plumbing).

    Demonstrates matrix expansion, override merging, per-run training/scoring
    and aggregation end to end (proposal §6.5). Metric values are sanity
    values, not results.

    Args:
        cfg: Smoke config dict.
        corpus: build_corpus() output.
        frontend: LogMelFrontend.
        batches: Training batches from build_smoke_batches().
        gmm: Fitted DiagonalGMM for the anchor posterior function.

    Returns:
        Ledger dict from run_matrix (n_runs, runs, aggregate).
    """
    from prever_bias.ablations.matrix import (
        AblationLevel,
        AblationMatrix,
        AblationSpec,
        merge_overrides,
    )
    from prever_bias.ablations.runner import run_matrix

    matrix = AblationMatrix(
        source="<smoke-plumbing:A7 subset>",
        defaults={"seeds": [0, 1]},
        specs=(
            AblationSpec(
                name="A7_control_windows",
                family="robustness",
                description="Control-window count K sweep (demo subset: K in {2, 4})",
                levels=(
                    AblationLevel(
                        id="k2",
                        overrides={"training.control_windows": 2, "training.steps": 3},
                    ),
                    AblationLevel(
                        id="k4",
                        overrides={"training.control_windows": 4, "training.steps": 3},
                    ),
                ),
                seeds=(0, 1),
            ),
        ),
    )

    def pipeline_fn(run: dict) -> dict:
        """Train a tiny verifier and score val under one run config.

        Args:
            run: Expanded run dict from the matrix.

        Returns:
            Dict with metrics (train_loss_last, val_auc, val_separation).
        """
        run_cfg = merge_overrides(cfg, run["overrides"])
        vcfg = VerifierConfig.from_dict(run_cfg)
        vcfg.n_phonemes = len(corpus["phoneme_vocab"])
        vcfg.n_chars = len(corpus["char_vocab"])
        set_global_seed(run["seed"])
        model = VerifierModel(vcfg)
        hist = train_verifier(
            model,
            batches[:1],
            vcfg,
            device="cpu",
            gmm_posteriors_fn=make_gmm_posterior_fn(gmm),
        )
        model.eval()
        val = score_validation_set(model, corpus, run_cfg, frontend)
        pos = val["scores"][val["labels"] == 1]
        neg = val["scores"][val["labels"] == 0]
        return {
            "metrics": {
                "train_loss_last": float(hist["history"]["total"][-1]),
                "val_auc": float(roc_auc(val["scores"], val["labels"])),
                "val_separation": float(score_separation(pos, neg)),
            }
        }

    return run_matrix(matrix, pipeline_fn, n_boot=200)


def main() -> int:
    """Run the full smoke pipeline and write the report.

    Returns:
        Process exit code (0 = PASS, 1 = FAIL).
    """
    t0 = time.time()
    cfg = load_smoke_config()
    seed = int(cfg["seed"])
    set_global_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    report: dict = {"meta": {"seed": seed, "config": "configs/smoke.yaml", "torch": torch.__version__}}
    checks: dict[str, bool] = {}

    # 1) corpus -----------------------------------------------------------
    corpus = build_corpus(cfg)
    frontend = LogMelFrontend(
        sample_rate=int(cfg["frontend"]["sample_rate"]),
        n_fft=int(cfg["frontend"]["n_fft"]),
        hop=int(cfg["frontend"]["hop"]),
        n_mels=int(cfg["frontend"]["n_mels"]),
    )
    report["data"] = {
        "n_hotwords": len(corpus["words"]),
        "n_near_miss": len(corpus["nm_map"]),
        "n_train_items": len(corpus["train_items"]),
        "n_train_with_insert": sum(1 for _res, w in corpus["train_items"] if w is not None
                                   and any(o.kind == "pos" for o in _res.occurrences)),
        "n_val_pos": len(corpus["val_pos_items"]),
        "n_val_neg": len(corpus["val_neg_items"]),
        "n_phonemes": len(corpus["phoneme_vocab"]),
        "n_chars": len(corpus["char_vocab"]),
    }

    # 2) training batches --------------------------------------------------
    batches = build_smoke_batches(cfg, corpus, frontend)
    checks["batches_built"] = len(batches) > 0

    # 3) model + GMM anchor -------------------------------------------------
    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = len(corpus["phoneme_vocab"])
    vcfg.n_chars = len(corpus["char_vocab"])
    model = VerifierModel(vcfg)
    gmm = make_gmm([b["mel"] for b in batches], int(cfg["gmm"]["n_clusters"]), int(cfg["gmm"]["seed"]))
    report["gmm"] = {
        "n_components": int(cfg["gmm"]["n_clusters"]),
        "utilization_entropy": round(
            gmm.cluster_utilization_entropy(
                np.concatenate(
                    [b["mel"].numpy().transpose(0, 2, 1).reshape(-1, b["mel"].shape[1]) for b in batches]
                )[:2000]
            ),
            4,
        ),
    }

    # 4) train --------------------------------------------------------------
    hist = train_verifier(
        model,
        batches,
        vcfg,
        device=str(cfg.get("device", "cpu")),
        gmm_posteriors_fn=make_gmm_posterior_fn(gmm),
    )
    report["training"] = {
        "steps": vcfg.steps,
        "loss_first": round(hist["history"]["total"][0], 6),
        "loss_last": round(hist["history"]["total"][-1], 6),
        "loss_curve": [round(v, 6) for v in hist["history"]["total"]],
        "l_anchor_present": "l_anchor" in hist["history"],
    }
    checks["losses_finite"] = all(np.isfinite(hist["history"]["total"]))

    # 5) score + calibrate + gate -------------------------------------------
    model.eval()
    val = score_validation_set(model, corpus, cfg, frontend)
    gate_cfg = cfg.get("gate", {})
    # Platt fallback per proposal §12.4: the smoke val set has far fewer
    # occurrences than the isotonic minimum (>= 5000 at base scale), and
    # isotonic ties on tiny sets make threshold selection fragile.
    gate = CalibratedGate(
        PlattCalibrator(),
        GateConfig(
            target_fpr=float(gate_cfg.get("target_fpr", 0.05)),
            min_val_occurrences=int(gate_cfg.get("min_val_occurrences", 0)),
        ),
    )
    gate.fit(val["scores"], val["labels"])
    probs = gate.predict_proba(val["scores"])
    achieved_fpr = float(np.mean(probs[val["labels"] == 0] >= gate.threshold))
    report["verifier_metrics"] = {
        "n_val": int(len(val["scores"])),
        "roc_auc": round(roc_auc(val["scores"], val["labels"]), 4),
        "fpr_at_95tpr": round(fpr_at_tpr(val["scores"], val["labels"], 0.95), 4),
        "separation": round(score_separation(val["scores"][val["labels"] == 1],
                                             val["scores"][val["labels"] == 0]), 4),
        "ece_raw_scores": round(ece(np.clip((val["scores"] - val["scores"].min())
                                            / max(1e-9, float(np.ptp(val["scores"]))), 0, 1), val["labels"]), 4),
        "ece_calibrated": round(ece(probs, val["labels"]), 4),
        "spearman_r_a_vs_outcome": round(spearman(val["r_a_raw"], val["labels"]), 4),
    }
    report["gate"] = {
        "target_fpr": gate.config.target_fpr,
        "threshold": round(gate.threshold, 6),
        "achieved_fpr_val": round(achieved_fpr, 4),
        "n_verified_total": int((probs >= gate.threshold).sum()),
    }
    checks["auc_finite"] = bool(np.isfinite(report["verifier_metrics"]["roc_auc"]))
    checks["gate_fpr_ok"] = achieved_fpr <= gate.config.target_fpr + 0.25  # tiny-val tolerance

    # 6) fusion demo + harness plumbing --------------------------------------
    demo = fusion_demo()
    mock_vocab = MockLLMAsr().vocab
    verified_mock_vocab = [w for w in corpus["words"] if w in mock_vocab]
    report["fusion_demo"] = {**demo, "verified_words_in_mock_vocab": verified_mock_vocab}
    report["harness_plumbing"] = {"plumbing_only": True, "results": harness_plumbing(corpus)}
    checks["fusion_demo_ok"] = demo["ok"]

    # 6.5) ablation runner plumbing (proposal §6.5) ---------------------------
    abl = ablations_plumbing(cfg, corpus, frontend, batches, gmm)
    report["ablations_plumbing"] = {"plumbing_only": True, **abl}
    means = [
        m["mean"]
        for lv in abl["aggregate"].get("A7_control_windows", {}).values()
        for m in lv["metrics"].values()
        if m
    ]
    checks["ablations_plumbing_ok"] = abl["n_runs"] == 4 and len(means) == 6 and all(np.isfinite(means))

    # 7) verdict --------------------------------------------------------------
    report["checks"] = checks
    report["status"] = "PASS" if all(checks.values()) else "FAIL"
    report["meta"]["elapsed_s"] = round(time.time() - t0, 2)

    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "smoke_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[PreVer-Bias smoke] status={report['status']} elapsed={report['meta']['elapsed_s']}s")
    print(f"[PreVer-Bias smoke] checks: {checks}")
    print(f"[PreVer-Bias smoke] report: {out_path}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())