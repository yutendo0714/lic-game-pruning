"""
Evaluation script for the proposed pruning method.

Evaluates a GamePrunableCheng2020Attn model on a set of images and reports:
  - bpp (bits per pixel)
  - PSNR (dB)
  - MS-SSIM
  - number of active channels
  - sparsity (fraction pruned)

Supports:
  --model_type  baseline  : standard cheng2020-attn (CompressAI pretrained)
  --model_type  pruned    : GamePrunableCheng2020Attn from checkpoint

Usage examples:

    # Evaluate CompressAI pretrained baseline
    python -m proposed.eval \\
        --model_type baseline --quality 3 \\
        --images /path/to/kodak --cuda

    # Evaluate game-trained + pruned model
    python -m proposed.eval \\
        --model_type pruned --checkpoint runs/game_q3/pruned.pth \\
        --threshold 0.05 \\
        --images /path/to/kodak --cuda

    # Compare baseline and pruned side-by-side (run twice and compare logs)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from compressai.zoo import cheng2020_attn as _pretrained_fn
from .model import GamePrunableCheng2020Attn


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_images(path: str) -> List[torch.Tensor]:
    """Load all PNG/JPG images from a directory as [1, C, H, W] tensors."""
    EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
    tf = transforms.ToTensor()
    images = []
    for fname in sorted(os.listdir(path)):
        if os.path.splitext(fname)[1].lower() not in EXTS:
            continue
        img = Image.open(os.path.join(path, fname)).convert("RGB")
        images.append(tf(img).unsqueeze(0))
    if not images:
        raise FileNotFoundError(f"No images found in {path}")
    return images


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def psnr_db(x_hat: torch.Tensor, x: torch.Tensor) -> float:
    mse = F.mse_loss(x_hat.clamp(0, 1), x).item()
    if mse <= 0:
        return float("inf")
    return -10.0 * math.log10(mse)


def ms_ssim_score(x_hat: torch.Tensor, x: torch.Tensor) -> float:
    try:
        from pytorch_msssim import ms_ssim
        return ms_ssim(x_hat.clamp(0, 1), x, data_range=1.0).item()
    except ImportError:
        # Fallback: SSIM using PyTorch (less accurate)
        from torchvision.transforms.functional import to_pil_image
        return float("nan")


def bpp_from_likelihoods(likelihoods: dict, num_pixels: int) -> float:
    return sum(
        (-torch.log2(lkl)).sum().item()
        for lkl in likelihoods.values()
    ) / num_pixels


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: torch.nn.Module, images: List[torch.Tensor], device: str) -> dict:
    model.eval()
    total_bpp, total_psnr, total_msssim = 0.0, 0.0, 0.0
    n = len(images)
    rows = []

    for i, img in enumerate(images):
        img = img.to(device)
        _, C, H, W = img.shape
        num_pixels = H * W  # per-image (not batch)

        t0 = time.time()
        out = model(img)
        elapsed = time.time() - t0

        bpp = bpp_from_likelihoods(out["likelihoods"], num_pixels)
        ps = psnr_db(out["x_hat"], img)
        ms = ms_ssim_score(out["x_hat"], img)

        total_bpp += bpp
        total_psnr += ps
        total_msssim += ms if not math.isnan(ms) else 0.0

        row = {
            "idx": i,
            "H": H, "W": W,
            "bpp": bpp,
            "psnr": ps,
            "ms_ssim": ms,
            "time_s": elapsed,
        }
        rows.append(row)
        print(f"  [{i+1:3d}/{n}]  {H}×{W}  "
              f"bpp={bpp:.4f}  PSNR={ps:.2f}dB  "
              f"MS-SSIM={ms:.4f}  t={elapsed:.2f}s")

    return {
        "avg_bpp": total_bpp / n,
        "avg_psnr": total_psnr / n,
        "avg_ms_ssim": total_msssim / n,
        "per_image": rows,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Evaluate baseline or pruned cheng2020-attn",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_type", choices=["baseline", "pruned"], required=True)
    p.add_argument("--quality", type=int, default=3, choices=[1, 2, 3, 4, 5, 6],
                   help="Quality for baseline model")
    p.add_argument("--metric", default="mse", choices=["mse", "ms-ssim"],
                   help="Metric for baseline pretrained weights")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Checkpoint path for pruned model")
    p.add_argument("--threshold", type=float, default=None,
                   help="Apply additional threshold at eval time (optional)")
    p.add_argument("--N", type=int, default=192)
    p.add_argument("--images", type=str, required=True,
                   help="Directory of test images (e.g. Kodak)")
    p.add_argument("--cuda", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    # --- Load model ---
    if args.model_type == "baseline":
        print(f"Loading CompressAI cheng2020-attn quality={args.quality} metric={args.metric}")
        model = _pretrained_fn(quality=args.quality, metric=args.metric, pretrained=True)
    else:
        if not args.checkpoint:
            raise ValueError("--checkpoint required for pruned model")
        print(f"Loading pruned model from {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device)
        model = GamePrunableCheng2020Attn(N=args.N)
        model.load_state_dict(ckpt["state_dict"])
        if args.threshold is not None:
            model.apply_threshold(args.threshold)
            print(f"Applied threshold={args.threshold}")
        print(f"Sparsity: {model.sparsity_summary()}")

    model = model.to(device)
    model.update(force=True)
    model.eval()

    # --- Load images ---
    print(f"\nLoading images from {args.images}")
    images = load_images(args.images)
    print(f"  {len(images)} images")

    # --- Evaluate ---
    print(f"\nEvaluating on {device}...")
    results = evaluate(model, images, device)

    print(f"\n{'='*50}")
    print(f"Summary:")
    print(f"  avg bpp    : {results['avg_bpp']:.4f}")
    print(f"  avg PSNR   : {results['avg_psnr']:.2f} dB")
    print(f"  avg MS-SSIM: {results['avg_ms_ssim']:.4f}")
    if args.model_type == "pruned":
        summ = model.sparsity_summary()
        print(f"  active ch  : {summ['n_active']}/{summ['n_total']}")
        print(f"  sparsity   : {summ['sparsity']:.3f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
