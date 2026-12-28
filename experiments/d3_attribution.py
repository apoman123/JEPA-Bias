"""WS-D D3.2 disc-head attribution: occlusion + gradient analysis (CPU).

The discriminative presence head carries the gate precision (C3.3/P4.2:
0.981-0.992); its input space IS the "wanted feature" candidate set:

    x = [z_w_pooled (d_model), e_h_pos (d_out), e_h_nm (d_out),
         e_h_pos - e_h_nm (d_out)]  ->  MLP(d_model+3*d_out -> 256 -> 1)

This script asks WHICH input blocks and dimensions drive the presence
decision, using the cached d3_extract blocks (no encoder re-run):

1. sanity: rebuild x from cached blocks, verify disc_head(x) reproduces
   the saved disc_logit (max abs err);
2. block occlusion: replace each block with (a) zeros, (b) the dataset
   mean -> recompute disc_logit -> AUC drops (present-vs-rest,
   present-vs-nearmiss) + mean |delta logit|;
3. gradients: d(logit)/dx per item (exact, analytic through the MLP);
   aggregate mean |grad| and mean |grad * x| (saliency) per block;
4. compact saliency map: top-20 dimensions per block by mean saliency,
   plus per-block saliency mass fractions.

Usage (CPU):
    .venv-gpu/bin/python experiments/d3_attribution.py \
        --extract outputs/experiments/d3_representation/d3_extract_en_p1.npz \
        --checkpoint outputs/experiments/verifier_p1_improved/checkpoint.pt \
        --name en_p1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import log
from d3_probe_battery import load_extract
from jepa_bias.eval.verifier_eval import roc_auc


def build_disc_head(checkpoint: Path, device: str = "cpu"):
    """Reconstruct just the disc-head MLP from a checkpoint.

    Args:
        checkpoint: path to checkpoint.pt.
        device: torch device.

    Returns:
        (head module, config dict).
    """
    from jepa_bias.training.train_verifier import VerifierConfig, VerifierModel

    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = VerifierConfig(**blob["config"])
    model = VerifierModel(cfg)
    model.load_state_dict(blob["model_state"], strict=False)
    model.to(device)
    model.eval()
    return model.disc_head, cfg, model


def occlude_blocks(X: np.ndarray, offsets: dict, mean_blocks: dict,
                   names: tuple[str, ...], mode: str, head) -> np.ndarray:
    """Return logits with the given blocks occluded (zeros or dataset mean).

    Args:
        X: (N, D) head inputs.
        offsets: name -> (lo, hi) column span.
        mean_blocks: name -> per-block dataset mean (1, d).
        names: blocks to occlude (one or several, e.g. all e_h blocks).
        mode: "zeros" or "mean".
        head: disc-head module.

    Returns:
        (N,) occluded logits.
    """
    Xocc = X.numpy().astype(np.float64).copy() if torch.is_tensor(X) else X.astype(np.float64).copy()
    for name in names:
        lo, hi = offsets[name]
        Xocc[:, lo:hi] = 0.0 if mode == "zeros" else mean_blocks[name]
    with torch.no_grad():
        return head(torch.tensor(Xocc, dtype=torch.float32)).squeeze(-1).numpy().astype(np.float64)


def _occlusion_result(lg, saved_logit, y_rest, pm, y_pm, baseline) -> dict:
    return {
        "auc_present_vs_rest": round(float(roc_auc(lg, y_rest)), 4),
        "auc_drop_vs_rest": round(baseline["present_vs_rest"] - float(roc_auc(lg, y_rest)), 4),
        "auc_present_vs_nearmiss": round(float(roc_auc(lg[pm], y_pm)), 4),
        "auc_drop_vs_nearmiss": round(baseline["present_vs_nearmiss"] - float(roc_auc(lg[pm], y_pm)), 4),
        "mean_abs_delta_logit": round(float(np.abs(lg - saved_logit).mean()), 4),
    }


def main() -> int:
    """Run occlusion + gradient attribution; write JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir",
                        default=str(common.OUT_DIR / "d3_representation"))
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    feats, meta = load_extract(Path(args.extract))
    head, cfg, model = build_disc_head(Path(args.checkpoint))
    if head is None:
        print("checkpoint has no disc_head; nothing to attribute")
        return 1

    d_model = cfg.d_model
    d_out = cfg.d_out
    zw = feats["disc_zw"].astype(np.float64)
    epos = feats["disc_epos"].astype(np.float64)
    enm = feats["disc_enm"].astype(np.float64)
    saved_logit = feats["disc_logit"].astype(np.float64)
    diff = epos - enm
    blocks = {"z_w": zw, "e_h_pos": epos, "e_h_nm": enm, "diff": diff}
    assert zw.shape[1] == d_model and epos.shape[1] == d_out

    cls = np.asarray(meta["cls"])
    y_rest = (cls == "present").astype(int)
    pm = np.isin(cls, ["present", "nearmiss"])
    y_pm = (cls[pm] == "present").astype(int)

    X = torch.tensor(np.concatenate(
        [zw, epos, enm, diff], axis=1), dtype=torch.float32)
    with torch.no_grad():
        rebuilt = head(X).squeeze(-1).numpy().astype(np.float64)
    sanity_err = float(np.abs(rebuilt - saved_logit).max())

    report: dict = {"meta": {"name": args.name, "n": int(len(cls)),
                             "d_model": d_model, "d_out": d_out,
                             "sanity_max_abs_logit_err": round(sanity_err, 6)},
                    "baseline_auc": {
                        "present_vs_rest": round(float(roc_auc(saved_logit, y_rest)), 4),
                        "present_vs_nearmiss": round(float(roc_auc(saved_logit[pm], y_pm)), 4),
                    }}

    # ---- gradients (exact via autograd on the cached x) ------------------
    Xg = X.clone().requires_grad_(True)
    logit = head(Xg).squeeze(-1)
    logit.sum().backward()
    grad = Xg.grad.numpy().astype(np.float64)  # (N, D)
    sal = np.abs(grad * X.numpy().astype(np.float64))

    offsets = {"z_w": (0, d_model), "e_h_pos": (d_model, d_model + d_out),
               "e_h_nm": (d_model + d_out, d_model + 2 * d_out),
               "diff": (d_model + 2 * d_out, d_model + 3 * d_out)}
    grad_stats: dict = {}
    saliency_map: dict = {}
    for name, (lo, hi) in offsets.items():
        g = grad[:, lo:hi]
        s = sal[:, lo:hi]
        grad_stats[name] = {
            "dim": hi - lo,
            "mean_abs_grad": round(float(np.abs(g).mean()), 6),
            "mean_abs_grad_x": round(float(s.mean()), 6),
            "saliency_mass_frac": round(
                float(s.sum() / sal.sum()), 4),
        }
        # top-k dims by mean saliency
        per_dim = s.mean(axis=0)
        top = np.argsort(per_dim)[::-1][: args.topk]
        saliency_map[name] = [
            {"dim": int(lo + t), "mean_saliency": round(float(per_dim[t]), 6)}
            for t in top
        ]
    report["gradient_stats"] = grad_stats
    report["saliency_topk"] = saliency_map

    # ---- block occlusion --------------------------------------------------
    occ: dict = {}
    mean_blocks = {k: v.mean(axis=0, keepdims=True) for k, v in blocks.items()}
    # Single-block occlusions (unchanged) + JOINT occlusion of all three
    # e_h blocks: diff is a deterministic function of e_h_pos/e_h_nm, so
    # single-block occlusion leaves redundant interaction copies in the
    # input; only the joint test shows whether the e_h pathway as a
    # whole is inert.
    targets: list[tuple[str, tuple[str, ...]]] = [(n, (n,)) for n in blocks]
    targets.append(("joint_eh", ("e_h_pos", "e_h_nm", "diff")))
    for mode in ("zeros", "mean"):
        for label, names in targets:
            lg = occlude_blocks(X, offsets, mean_blocks, names, mode, head)
            occ[f"{mode}_{label}"] = _occlusion_result(
                lg, saved_logit, y_rest, pm, y_pm, report["baseline_auc"])
    report["occlusion"] = occ

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(out_dir / f"d3_attribution_{args.name}.json", report)
    common.write_json(out_dir / f"d3_attribution_{args.name}_saliency.json",
                      saliency_map)

    # ---- summary print ----------------------------------------------------
    print("=" * 78)
    print(f"D3.2 DISC-HEAD ATTRIBUTION — {args.name}")
    print("=" * 78)
    print(f"sanity: max |rebuilt - saved| logit err = {sanity_err:.2e}")
    print(f"baseline AUC: p-vs-rest={report['baseline_auc']['present_vs_rest']} "
          f"p-vs-nm={report['baseline_auc']['present_vs_nearmiss']}")
    print("\n-- gradient/saliency per block --")
    for name, v in grad_stats.items():
        print(f"  {name:8s} dim={v['dim']:4d}  mean|g|={v['mean_abs_grad']:.2e}  "
              f"mean|g*x|={v['mean_abs_grad_x']:.2e}  saliency_mass={v['saliency_mass_frac']:.3f}")
    print("\n-- occlusion (AUC drop vs baseline) --")
    for k, v in occ.items():
        print(f"  {k:16s} drop_rest={v['auc_drop_vs_rest']:+.4f}  "
              f"drop_nm={v['auc_drop_vs_nearmiss']:+.4f}  "
              f"|dlogit|={v['mean_abs_delta_logit']:.4f}")
    print("=" * 78)
    log(f"results -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
