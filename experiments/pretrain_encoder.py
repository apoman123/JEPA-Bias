"""S-JEPA-style encoder pretraining: GMM-anchored masked latent prediction.

Proposal §4.1 (soft-grounded JEPA): mask random mel spans, predict the masked
encoder latents from the visible context via ``MaskedLatentPredictor``, and
anchor the representation with GMM soft posteriors (KL) to prevent collapse
(S-JEPA / GMM-Anchored JEPA recipe). An EMA target encoder supplies the
prediction targets (standard JEPA; Glas-JEPA instead drops the EMA -- noted in
the plan as a scaled variant).

The pretrained encoder is checkpointed so Phase 2 can initialize the verifier
encoder from it. The architecture below MUST match ``EXP_CONFIG`` in
``train_verifier_exp.py`` (d_model=192, n_layers=4, n_heads=6, ffn_mult=2,
patch_frames=3, n_clusters=64) so the state dict loads into
``VerifierModel.encoder`` without reshaping. WS-D D1.7 follow-up (2026-12-28):
``--d-model/--n-layers/--n-heads/--ffn-mult/--patch-frames/--pred-n-layers``
(same flags as the verifier scripts, via ``common.add_size_args``) override
ENC/PRED for size-matched M/L pretrains; the checkpoint's recorded config
captures the actual ENC/PRED so downstream loading stays shape-exact.

Data: clean LibriSpeech rare5k segments (``experiments/data/segments/{train,
dev}``) cropped to 4 s windows -- NO inserted hotwords (self-supervised,
label-free). dev is included for volume; test is held out.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/pretrain_encoder.py --steps 3000
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import DATA_DIR, OUT_DIR, SAMPLE_RATE, log

from jepa_bias.data.gmm import DiagonalGMM
from jepa_bias.models.encoder import JEPAEncoder, MaskedLatentPredictor
from jepa_bias.training.losses import (
    anchor_kl_loss,
    anchor_weight_schedule,
    prediction_loss,
)
from jepa_bias.training.masking import apply_window_mask, window_key_mask, window_offsets

# Encoder/predictor architecture -- must match the verifier (EXP_CONFIG).
ENC = dict(
    n_mels=128, d_model=192, n_layers=4, n_heads=6,
    ffn_mult=2, patch_frames=3, n_clusters=64,
)
PRED = dict(d_model=192, n_layers=4, n_heads=6, ffn_mult=2, max_win=512)

PRETRAIN_DIR = OUT_DIR / "encoder_pretrain"


def load_chunk_mels(
    splits: list[str],
    frontend,
    device: str,
    crop_sec: float = 4.0,
    max_chunks: int | None = None,
    segments_dir: str = "segments",
) -> torch.Tensor:
    """Crop clean segments to fixed windows and compute log-mel.

    Args:
        splits: Segment split names (e.g. ``["train", "dev"]``).
        frontend: LogMelFrontend (moved to ``device`` internally).
        device: Device for the STFT.
        crop_sec: Crop length in seconds (equal length keeps batches valid).
        max_chunks: Optional cap on the total chunk count.
        segments_dir: Segment pool dir under DATA_DIR (``segments_116h`` for
            the Improvement-6 scale-up learning curve).

    Returns:
        Float32 tensor of shape (N, n_mels, T) on CPU.
    """
    crop_samples = int(crop_sec * SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    for split in splits:
        blob = np.load(DATA_DIR / segments_dir / f"{split}.npz")
        flat, offsets = blob["waveforms"], blob["offsets"]
        for i, o in enumerate(offsets):
            e = offsets[i + 1] if i + 1 < len(offsets) else flat.size
            wav = flat[o:e]
            for s in range(0, len(wav) - crop_samples + 1, crop_samples):
                chunks.append(wav[s : s + crop_samples])
                if max_chunks is not None and len(chunks) >= max_chunks:
                    break
            if max_chunks is not None and len(chunks) >= max_chunks:
                break
    fe = frontend.to(device)
    n = len(chunks)
    # Preallocate the mel output and fill it in place. The naive
    # np.stack(chunks) + torch.cat(mels) peaks at ~3x the mel tensor (stacked
    # audio + mel list + cat copy) -- ~500GB at 960h scale, which OOMs a
    # 499GB host; prealloc+fill stays at ~1x (the output) plus one 512-chunk
    # batch (~130MB), so the same code path scales from 116h to 960h.
    with torch.no_grad():
        probe = fe(torch.from_numpy(np.stack(chunks[:1])).to(device))  # (1, M, T)
    out = torch.empty(n, probe.shape[1], probe.shape[2], dtype=torch.float32)
    with torch.no_grad():
        for b in range(0, n, 512):
            w = torch.from_numpy(np.stack(chunks[b : b + 512])).to(device)
            out[b : b + w.shape[0]] = fe(w).detach().cpu()
    log(f"pretrain mels: {tuple(out.shape)} ({crop_sec}s crops from {splits})")
    return out


def fit_gmm_mels(mels: torch.Tensor, n_clusters: int, seed: int, max_frames: int = 20000) -> DiagonalGMM:
    """Fit the anchor GMM on a subsample of mel frames.

    Args:
        mels: (N, n_mels, T) mel tensor.
        n_clusters: Component count K.
        seed: RNG seed.
        max_frames: EM subsample cap.

    Returns:
        Fitted DiagonalGMM.
    """
    n = mels.shape[0]
    sub = mels[ np.random.default_rng(seed).choice(n, min(n, 200)) ]
    frames = np.concatenate([m.numpy().T for m in sub], axis=0)  # (N', n_mels)
    if len(frames) > max_frames:
        idx = np.random.default_rng(seed).choice(len(frames), max_frames, replace=False)
        frames = frames[idx]
    gmm = DiagonalGMM(n_components=n_clusters, seed=seed)
    gmm.fit(frames)
    return gmm


def make_gmm_posterior_fn(gmm: DiagonalGMM):
    """Build the mel -> GMM soft-posterior callable (anchor target).

    Args:
        gmm: Fitted DiagonalGMM.

    Returns:
        Callable (B, M, T) tensor -> (B, T, K) float32 tensor (CPU).
    """

    def fn(mel: torch.Tensor) -> torch.Tensor:
        b, m, t = mel.shape
        frames = mel.detach().cpu().numpy().transpose(0, 2, 1).reshape(-1, m)
        post = gmm.soft_posteriors(frames).reshape(b, t, -1)
        return torch.from_numpy(post.astype(np.float32))

    return fn


def make_gmm_posterior_fn_gpu(gmm: DiagonalGMM, device: str):
    """GPU soft-posterior callable (torch matmul; avoids the CPU (N,K,D) tensor).

    Mathematically identical to :meth:`DiagonalGMM.soft_posteriors` (float64),
    but expands the Mahalanobis quad as
    ``sum_d (x-mean)^2/var = (x^2)@inv_var.T - 2*x@(mean*inv_var).T + const``
    so it runs as two ``(N,D) @ (D,K)`` matmuls without materialising
    ``(N,K,D)``. The CPU numpy path is the pretrain bottleneck at scale
    (~31M frames at 116h -> ~15 min single-core, GPU idle; ~10x that at
    960h), so this moves the anchor-target precompute to the GPU.

    Args:
        gmm: Fitted DiagonalGMM (``means``/``vars`` (K,D), ``weights`` (K,)).
        device: torch device string to run on (e.g. ``"cuda"``).

    Returns:
        Callable ``(B, M, T)`` CPU tensor -> ``(B, T, K)`` float32 tensor on
        ``device``.
    """
    means = torch.as_tensor(gmm.means, dtype=torch.float64, device=device)
    var = torch.as_tensor(gmm.vars, dtype=torch.float64, device=device)
    weights = torch.as_tensor(gmm.weights, dtype=torch.float64, device=device)
    inv_var = 1.0 / var                                  # (K, D)
    inv_var_t = inv_var.t().contiguous()                 # (D, K)
    mean_inv_var_t = (means * inv_var).t().contiguous()  # (D, K)
    const_k = (means * means * inv_var).sum(dim=1)       # (K,)
    log_det = torch.log(var).sum(dim=1)                  # (K,)
    log_w = torch.log(weights + 1e-12)                   # (K,)
    log_2pi = float(np.log(2.0 * np.pi))

    def fn(mel: torch.Tensor) -> torch.Tensor:
        b, m, t = mel.shape
        x = mel.to(device=device, dtype=torch.float64).transpose(1, 2).reshape(-1, m)
        d = x.shape[1]
        quad = (x * x) @ inv_var_t - 2.0 * (x @ mean_inv_var_t) + const_k[None, :]
        log_resp = -0.5 * (d * log_2pi + log_det[None, :] + quad) + log_w[None, :]
        log_resp = log_resp - log_resp.max(dim=1, keepdim=True).values
        resp = torch.exp(log_resp)
        post = resp / resp.sum(dim=1, keepdim=True)
        return post.reshape(b, t, -1).to(torch.float32)

    return fn


def anchor_utilization_entropy(anchor_logits: torch.Tensor) -> float:
    """Batch-mean anchor-head cluster entropy (collapse monitor).

    Args:
        anchor_logits: (B, T, K) anchor head logits.

    Returns:
        Entropy in nats; max is log(K). Low value => representation collapse.
    """
    with torch.no_grad():
        p = anchor_logits.softmax(-1).mean(dim=(0, 1))  # (K,)
        return float(-(p * (p + 1e-12).log()).sum().item())


def peak_vram_mb(allocated_bytes: int | None = None) -> float | None:
    """Peak CUDA memory allocated so far, in MB (F2).

    Args:
        allocated_bytes: Explicit byte count to convert (test seam);
            ``None`` queries ``torch.cuda.max_memory_allocated()``.

    Returns:
        Peak VRAM in MB, or ``None`` when CUDA is unavailable.
    """
    if allocated_bytes is None:
        if not torch.cuda.is_available():
            return None
        allocated_bytes = torch.cuda.max_memory_allocated()
    return round(float(allocated_bytes) / 1e6, 1)


def main() -> int:
    """Run S-JEPA encoder pretraining.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--win-len", type=int, default=32, help="masked span length (frames)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--lam-k", type=float, default=1.0, help="anchor weight start")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--splits", type=str, default="train,dev")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--segments-dir", type=str, default="segments",
                        help="segment pool dir under DATA_DIR (segments_116h for scale-up)")
    parser.add_argument("--output-dir", type=str, default="encoder_pretrain",
                        help="output dir under OUT_DIR (encoder_pretrain_116h for scale-up)")
    # WS-D D1.7 follow-up (2026-12-28 overnight): size-matched pretrain at
    # M/L encoder sizes (960h directive). Shared size-flag wiring; masked
    # predictor depth follows --n-layers unless --pred-n-layers pins it.
    common.add_size_args(parser)
    args = parser.parse_args()
    global PRETRAIN_DIR, ENC, PRED  # allow --output-dir override (learning-curve stages)
    PRETRAIN_DIR = OUT_DIR / args.output_dir
    if args.d_model is not None:
        ENC = {**ENC, "d_model": args.d_model}
        PRED = {**PRED, "d_model": args.d_model}
    if args.n_layers is not None:
        ENC = {**ENC, "n_layers": args.n_layers}
        PRED = {**PRED, "n_layers": args.n_layers}
    if args.pred_n_layers is not None:
        PRED = {**PRED, "n_layers": args.pred_n_layers}
    if args.n_heads is not None:
        ENC = {**ENC, "n_heads": args.n_heads}
        PRED = {**PRED, "n_heads": args.n_heads}
    if args.ffn_mult is not None:
        ENC = {**ENC, "ffn_mult": args.ffn_mult}
        PRED = {**PRED, "ffn_mult": args.ffn_mult}
    if args.patch_frames is not None:
        ENC = {**ENC, "patch_frames": args.patch_frames}
    if args.config_override:
        import json as _json
        ov = _json.loads(args.config_override)
        if "enc" in ov:
            ENC = {**ENC, **ov["enc"]}
        if "pred" in ov:
            PRED = {**PRED, **ov["pred"]}
    log(f"pretrain arch: enc={ENC} pred={PRED}")

    device, gpu_name = common.get_device()
    log(f"device: {gpu_name}")
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    common.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    frontend = scoring.make_frontend()
    mels = load_chunk_mels(
        args.splits.split(","), frontend, device,
        crop_sec=4.0, max_chunks=args.max_chunks, segments_dir=args.segments_dir,
    )
    n_mels, T = mels.shape[1], mels.shape[2]
    if args.win_len >= T:
        raise ValueError(f"win_len {args.win_len} >= T {T}")

    gmm = fit_gmm_mels(mels, ENC["n_clusters"], args.seed)
    gmm_fn = make_gmm_posterior_fn_gpu(gmm, device)
    log(f"gmm fitted (K={ENC['n_clusters']}); posterior on {device}")
    # Precompute anchor targets: GMM posteriors depend only on the (fixed)
    # clean mel, so compute once for all chunks instead of per-step numpy on
    # CPU -- the per-step posterior was the bottleneck leaving the GPU idle.
    # 960h scale: the full posterior (709276, 401, 64) float32 = 72.9 GB no
    # longer fits on-GPU, and torch.cat would need a 2nd copy there (135 GiB >
    # 94.97 GiB) -> CUDA OOM. Move each chunk to CPU RAM as computed (GPU holds
    # one chunk transiently; memory stays flat) and concat on CPU. The training
    # loop already does post_all[idx].to(device) per step, so a CPU-resident
    # post_all is correct and keeps GPU memory bounded.
    t_pre = time.time()
    post_all = torch.cat(
        [gmm_fn(mels[b : b + 512]).cpu() for b in range(0, mels.shape[0], 512)], dim=0
    )
    log(
        f"posteriors precomputed {tuple(post_all.shape)} on {post_all.device} "
        f"in {time.time() - t_pre:.1f}s"
    )

    encoder = JEPAEncoder(**ENC).to(device)
    masked_predictor = MaskedLatentPredictor(**PRED).to(device)
    target_encoder = copy.deepcopy(encoder).to(device)
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in encoder.parameters()) + sum(
        p.numel() for p in masked_predictor.parameters()
    )
    log(f"trainable params: {n_params/1e6:.2f}M (encoder+masked_predictor)")

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(masked_predictor.parameters()), lr=args.lr
    )
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    max_anchor_ent = float(np.log(ENC["n_clusters"]))

    ckpt_path = PRETRAIN_DIR / "encoder_pretrain.pt"
    history: list[dict] = []
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    encoder.train()
    masked_predictor.train()

    for step in range(args.steps):
        idx = rng.integers(0, mels.shape[0], args.batch_size)
        mel = mels[idx].to(device)  # (B, n_mels, T)
        b = mel.shape[0]
        starts = rng.integers(0, T - args.win_len, b)
        # apply_window_mask expects a PER-ITEM list of spans: spans[b] = [(s,e)].
        spans = [[(int(s), int(s) + args.win_len)] for s in starts]

        with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else _nullctx():
            masked_mel = apply_window_mask(mel, spans)
            ctx_states, anchor_logits = encoder(masked_mel)
            key_mask = torch.stack(
                [window_key_mask(T, sp) for sp in spans], dim=0
            ).to(device)
            offsets = window_offsets(args.win_len).unsqueeze(0).expand(b, -1).to(device)
            pred = masked_predictor(ctx_states, key_mask, offsets)  # (B, W, d)

            with torch.no_grad():
                target_states, _ = target_encoder(mel)  # clean, EMA encoder
                tgt = torch.stack(
                    [target_states[i, int(starts[i]) : int(starts[i]) + args.win_len, :] for i in range(b)],
                    dim=0,
                )  # (B, W, d)
                posteriors = post_all[idx].to(device)  # (B, T, K) precomputed anchor target

            l_pred = prediction_loss(pred, tgt)
            lam_k = anchor_weight_schedule(step, args.steps, args.lam_k, args.lam_k * 0.1, 0.3)
            l_anchor = anchor_kl_loss(anchor_logits.float(), posteriors)
            loss = l_pred + lam_k * l_anchor

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(masked_predictor.parameters()), args.grad_clip
            )
        optimizer.step()
        with torch.no_grad():
            for tp, mp in zip(target_encoder.parameters(), encoder.parameters()):
                tp.mul_(args.ema_decay).add_(mp.detach(), alpha=1.0 - args.ema_decay)

        if (step + 1) % args.log_every == 0 or step == 0:
            ent = anchor_utilization_entropy(anchor_logits)
            rec = {
                "step": step,
                "l_pred": round(float(l_pred.detach()), 4),
                "l_anchor": round(float(l_anchor.detach()), 4),
                "lam_k": round(lam_k, 3),
                "anchor_entropy": round(ent, 3),
                "anchor_entropy_frac": round(ent / max_anchor_ent, 3),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            log(
                f"step {step}: l_pred={rec['l_pred']} l_anchor={rec['l_anchor']} "
                f"anchor_ent={rec['anchor_entropy']}({rec['anchor_entropy_frac']:.0%}) "
                f"[{rec['elapsed_s']}s]"
            )

        if (step + 1) % args.checkpoint_every == 0 or step == args.steps - 1:
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "masked_predictor": masked_predictor.state_dict(),
                    "target_encoder": target_encoder.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "config": {"enc": ENC, "pred": PRED, "args": vars(args)},
                    "history": history,
                },
                ckpt_path,
            )
            log(f"checkpoint -> {ckpt_path} (step {step})")

    peak_vram = peak_vram_mb()
    common.write_json(
        PRETRAIN_DIR / "history.json",
        {"history": history, "config": vars(args), "n_params": n_params,
         "gpu": gpu_name, "total_seconds": round(time.time() - t0, 1),
         "peak_vram_mb": peak_vram},
    )
    log(f"pretraining done in {(time.time()-t0)/60:.1f} min "
        f"(peak_vram_mb={peak_vram})")
    return 0


def _nullctx():
    import contextlib

    return contextlib.nullcontext()


if __name__ == "__main__":
    raise SystemExit(main())