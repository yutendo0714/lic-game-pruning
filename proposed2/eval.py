"""
Evaluation script for Cheng2020 (baseline and pruned) on full-size test images.

Computes BPP, PSNR, MS-SSIM on a Kodak-style dataset and prints a summary table.
Supports both the standard Cheng2020Attention and the pruned PrunableCheng2020.

Usage
─────
# Evaluate compressai pretrained baseline (quality 4):
python -m proposed2.eval --quality 4 --pretrained --dataset /path/to/kodak

# Evaluate a fine-tuned pruned model:
python -m proposed2.eval \\
    --checkpoint checkpoints/pruned/q4_lmbda0.013/finetune_best.pth.tar \\
    --quality 4 --threshold 0.3 \\
    --dataset /path/to/kodak

# Quick comparison: baseline vs. pruned
python -m proposed2.eval --quality 4 --pretrained --dataset /path/to/kodak
python -m proposed2.eval --quality 4 --threshold 0.3 \\
    --checkpoint checkpoints/pruned/q4_lmbda0.013/finetune_best.pth.tar \\
    --dataset /path/to/kodak
"""

import argparse
import math
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from pytorch_msssim import ms_ssim

from compressai.datasets import ImageFolder


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pad(x: torch.Tensor, p: int = 64):
    h, w   = x.size(2), x.size(3)
    ph, pw = math.ceil(h/p)*p - h, math.ceil(w/p)*p - w
    return F.pad(x, (0, pw, 0, ph)), (ph, pw)


def _unpad(x: torch.Tensor, pad) -> torch.Tensor:
    ph, pw = pad
    return x[:,:,:x.size(2)-ph,:x.size(3)-pw] if (ph or pw) else x


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a, b).item()
    return -10 * math.log10(mse + 1e-12)


def _msssim_db(a: torch.Tensor, b: torch.Tensor) -> float:
    val = ms_ssim(a, b, data_range=1.0).item()
    return -10 * math.log10(1 - val + 1e-12)


# ─────────────────────────────────────────────────────────────────────────────
# Core evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    total_bpp = total_psnr = total_msssim = n = 0.0

    for batch in loader:
        if batch is None:
            continue
        x = batch.to(device)
        N, _, H, W = x.size()
        num_pixels = N * H * W

        x_pad, pad = _pad(x)
        out        = model(x_pad)
        x_hat      = _unpad(out["x_hat"], pad).clamp(0, 1)

        bpp = sum(
            torch.log(lk).sum() / (-math.log(2) * num_pixels)
            for lk in out["likelihoods"].values()
        ).item()

        total_bpp    += bpp
        total_psnr   += _psnr(x_hat, x)
        total_msssim += _msssim_db(x_hat, x)
        n += 1

    if n == 0:
        return {}
    return {
        "n_images": int(n),
        "bpp":      total_bpp    / n,
        "psnr":     total_psnr   / n,
        "msssim":   total_msssim / n,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Arguments
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv):
    p = argparse.ArgumentParser(description="Evaluate Cheng2020 / PrunableCheng2020")

    p.add_argument("-d", "--dataset", required=True,
                   help="Test dataset root (Kodak-style — full-size images)")
    p.add_argument("--quality", type=int, default=4, choices=range(1, 7),
                   help="Cheng2020 quality level (determines N)")

    # Source of model weights
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pretrained", action="store_true",
                   help="Use compressai pretrained weights (no pruning)")
    g.add_argument("--checkpoint",
                   help="Path to a pruning checkpoint (PrunableCheng2020)")

    p.add_argument("--threshold", type=float, default=None,
                   help="Hard-prune at this threshold before evaluation "
                        "(only with --checkpoint)")
    p.add_argument("--cuda", action="store_true", default=True)
    p.add_argument("-n", "--num-workers", type=int, default=2)
    return p.parse_args(argv)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(argv):
    args   = parse_args(argv)
    device = torch.device(
        "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    )

    # ── Load model ────────────────────────────────────────────────────
    if args.pretrained:
        from compressai.zoo import cheng2020_attn
        model = cheng2020_attn(quality=args.quality, pretrained=True).to(device)
        model_label = f"cheng2020-attn  quality={args.quality}  (pretrained)"
        n_params = sum(p.numel() for p in model.parameters())
        mask_info = None
    else:
        from .model import PrunableCheng2020
        model = PrunableCheng2020.from_checkpoint(
            args.checkpoint, quality=args.quality, device=str(device)
        )
        if args.threshold is not None:
            model.apply_threshold(args.threshold)
        sp = model.get_sparsity(args.threshold or 0.5)
        model_label = (
            f"PrunableCheng2020  quality={args.quality}"
            + (f"  τ={args.threshold}" if args.threshold else "")
        )
        n_params  = sum(p.numel() for p in model.parameters())
        mask_info = sp

    model.update()

    # ── Dataset ───────────────────────────────────────────────────────
    loader = DataLoader(
        ImageFolder(args.dataset, split="test",
                    transform=transforms.ToTensor()),
        batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    print(f"Test images: {len(loader.dataset)}")

    # ── Evaluate ──────────────────────────────────────────────────────
    metrics = evaluate(model, loader, device)

    # ── Print table ───────────────────────────────────────────────────
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  Model      : {model_label}")
    print(f"  Parameters : {n_params:,}")
    if mask_info:
        t = mask_info["total"]
        print(
            f"  Pruned ch  : {t['pruned']}/{t['total']}"
            f"  ({t['ratio']*100:.1f}%)"
        )
    print(sep)
    print(f"  Images     : {metrics['n_images']}")
    print(f"  BPP        : {metrics['bpp']:.4f}")
    print(f"  PSNR       : {metrics['psnr']:.2f} dB")
    print(f"  MS-SSIM    : {metrics['msssim']:.2f} dB")
    print(sep)


if __name__ == "__main__":
    main(sys.argv[1:])
