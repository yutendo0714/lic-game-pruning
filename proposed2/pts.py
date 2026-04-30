"""
Quality-Aware Pruning Threshold Search (PTS-LIC style).

Motivation
──────────
After game-based importance learning, each channel has a participation value
s_i ∈ [0, 1].  The optimal pruning threshold is quality-dependent: low-quality
models (small λ) can tolerate more aggressive pruning; high-quality models
(large λ) need to preserve more channels.

Algorithm
─────────
For a given quality level λ:
    1. Enumerate threshold candidates T ⊂ [0, 1].
    2. For each τ ∈ T:
       a. Deep-copy the model and apply hard pruning: s_i < τ → 0.
       b. Evaluate RD loss (BPP + λ·MSE) on the validation set.
       c. Record (τ, sparsity, RD-loss, BPP, PSNR).
    3. Return τ* = argmin RD-loss  subject to  sparsity ≥ min_sparsity.

Reference: PTS-LIC (VCIP 2023) §III-B adapted to game-learned s_i.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from compressai.losses import RateDistortionLoss

from .model import PrunableCheng2020


# ─────────────────────────────────────────────────────────────────────────────
# Internal: padded full-image RD evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _pad(x: torch.Tensor, p: int = 64):
    h, w    = x.size(2), x.size(3)
    new_h   = math.ceil(h / p) * p
    new_w   = math.ceil(w / p) * p
    ph, pw  = new_h - h, new_w - w
    return F.pad(x, (0, pw, 0, ph)), (ph, pw)


def _unpad(x: torch.Tensor, pad) -> torch.Tensor:
    ph, pw = pad
    return x[:, :, :x.size(2)-ph, :x.size(3)-pw] if (ph or pw) else x


@torch.no_grad()
def _eval_rd(
    model: PrunableCheng2020,
    loader: DataLoader,
    lmbda: float,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> tuple[float, float, float]:
    """Return (avg RD-loss, avg BPP, avg PSNR) over loader (full-size images)."""
    criterion = RateDistortionLoss(lmbda=lmbda)
    model.eval()
    total_rd = total_bpp = total_psnr = n = 0.0

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = batch.to(device)
        N, _, H, W = x.size()
        num_pixels = N * H * W

        x_pad, pad = _pad(x)
        out        = model(x_pad)
        out["x_hat"] = _unpad(out["x_hat"], pad).clamp(0, 1)

        bpp = sum(
            torch.log(lk).sum() / (-math.log(2) * num_pixels)
            for lk in out["likelihoods"].values()
        ).item()
        mse  = F.mse_loss(out["x_hat"], x).item()
        psnr = -10 * math.log10(mse + 1e-12)
        rd   = bpp + lmbda * 255**2 * mse

        total_rd   += rd
        total_bpp  += bpp
        total_psnr += psnr
        n += 1

    if n == 0:
        return float("inf"), 0.0, 0.0
    return total_rd / n, total_bpp / n, total_psnr / n


# ─────────────────────────────────────────────────────────────────────────────
# PTSSearch
# ─────────────────────────────────────────────────────────────────────────────

class PTSSearch:
    """Quality-aware threshold search on top of game-learned participation values.

    The model is NOT modified in-place during search — deep copies are used.

    Args:
        model:        A PrunableCheng2020 after game-based importance training.
        val_loader:   DataLoader over the validation / Kodak test set.
        device:       Evaluation device.
        thresholds:   Candidate threshold values τ ∈ [0, 1].
        min_sparsity: Minimum sparsity fraction to accept a candidate.
                      Set to 0.0 to disable (pure RD optimisation).
        max_batches:  Cap validation batches per candidate (for speed).
    """

    DEFAULT_THRESHOLDS = [
        0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80,
    ]

    def __init__(
        self,
        model: PrunableCheng2020,
        val_loader: DataLoader,
        device: torch.device,
        thresholds: Optional[list[float]] = None,
        min_sparsity: float = 0.0,
        max_batches: Optional[int] = None,
    ) -> None:
        self.model        = model
        self.val_loader   = val_loader
        self.device       = device
        self.thresholds   = thresholds or self.DEFAULT_THRESHOLDS
        self.min_sparsity = min_sparsity
        self.max_batches  = max_batches

    def search(self, lmbda: float, verbose: bool = True) -> dict:
        """Search for the optimal threshold for quality level λ.

        Returns::

            {
                "best_threshold": float,
                "best_rd_loss":   float,
                "best_bpp":       float,
                "best_psnr":      float,
                "best_sparsity":  float,
                "results":        list[dict],   # full grid scan
            }
        """
        results = []

        if verbose:
            print(f"\n[PTSSearch] λ={lmbda}  "
                  f"scanning {len(self.thresholds)} threshold candidates …")
            print(f"  {'τ':>6}  {'sparsity':>9}  {'RD-loss':>9}  "
                  f"{'BPP':>7}  {'PSNR':>7}")

        for tau in self.thresholds:
            m = copy.deepcopy(self.model).to(self.device)
            m.apply_threshold(tau)
            m.eval()

            sp = m.get_sparsity(tau)["total"]["ratio"]
            if sp < self.min_sparsity and tau > 0.0:
                del m
                continue

            rd, bpp, psnr = _eval_rd(
                m, self.val_loader, lmbda, self.device, self.max_batches
            )
            results.append(
                {"threshold": tau, "sparsity": sp,
                 "rd_loss": rd, "bpp": bpp, "psnr": psnr}
            )

            if verbose:
                print(f"  {tau:>6.3f}  {sp:>9.3f}  {rd:>9.4f}  "
                      f"{bpp:>7.4f}  {psnr:>7.2f}")
            del m

        if not results:
            raise RuntimeError(
                "No candidate met the min_sparsity constraint.  "
                "Lower min_sparsity or run more game-training epochs."
            )

        best = min(results, key=lambda r: r["rd_loss"])
        if verbose:
            print(f"\n  → Best τ={best['threshold']:.3f}  "
                  f"sparsity={best['sparsity']:.3f}  "
                  f"RD={best['rd_loss']:.4f}  "
                  f"BPP={best['bpp']:.4f}  "
                  f"PSNR={best['psnr']:.2f} dB")

        return {
            "best_threshold": best["threshold"],
            "best_rd_loss":   best["rd_loss"],
            "best_bpp":       best["bpp"],
            "best_psnr":      best["psnr"],
            "best_sparsity":  best["sparsity"],
            "results":        results,
        }
