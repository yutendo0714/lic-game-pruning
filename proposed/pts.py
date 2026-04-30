"""
PTS (Pruning Threshold Search) for quality-aware channel pruning.

Adapts PTS-LIC (VCIP 2023) to work with game-learned participation scores.
After Stage 2 (game importance learning), each channel has a score
s_i ∈ [0, 1].  The task of PTS is to find the threshold ε that minimises the
RD cost R + λD after hard-pruning all channels with s_i < ε.

Key difference from PTS-LIC:
  PTS-LIC searches thresholds over heuristic importance (e.g. magnitude).
  Here the scores are RD-aware and competition-aware (game-theoretic), so the
  search operates on a better-calibrated importance distribution, leading to
  tighter RD curves per quality level.

Usage:
    # After training Stage 2 (example: quality=3, lmbda=0.0075):
    best_eps, results = search_threshold(model, val_loader, lmbda=0.0075, device="cuda")
    model.apply_threshold(best_eps)
    # Then Stage 4: finetune the thresholded model.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# RD evaluation helpers
# ---------------------------------------------------------------------------

def _bpp_from_likelihoods(likelihoods: dict, num_pixels: int) -> float:
    """Compute bits-per-pixel from a likelihoods dict (training proxy)."""
    bpp = sum(
        (-torch.log2(lkl)).sum().item()
        for lkl in likelihoods.values()
    ) / num_pixels
    return bpp


def _psnr(mse: float, max_val: float = 1.0) -> float:
    if mse <= 0:
        return float("inf")
    return -10.0 * math.log10(mse / (max_val ** 2))


def evaluate_rd(
    model,
    loader: DataLoader,
    lmbda: float,
    device: str,
) -> Tuple[float, float, float]:
    """
    Evaluate average bpp, PSNR (dB), and RD-loss (bpp + λ·255²·MSE) on loader.

    Returns:
        (avg_bpp, avg_psnr_dB, avg_rd_loss)
    """
    model.eval()
    total_bpp, total_psnr, total_rd = 0.0, 0.0, 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            # DataLoader may return a list/tuple (e.g. TensorDataset) or a tensor
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(device)
            B, C, H, W = images.shape
            num_pixels = B * H * W

            out = model(images)

            bpp = _bpp_from_likelihoods(out["likelihoods"], num_pixels)
            mse = F.mse_loss(out["x_hat"].clamp(0, 1), images).item()
            psnr = _psnr(mse)
            rd = bpp + lmbda * (255.0 ** 2) * mse

            total_bpp += bpp
            total_psnr += psnr
            total_rd += rd
            n_batches += 1

    if n_batches == 0:
        raise ValueError("val_loader is empty")

    return total_bpp / n_batches, total_psnr / n_batches, total_rd / n_batches


# ---------------------------------------------------------------------------
# Threshold search
# ---------------------------------------------------------------------------

def search_threshold(
    model,
    val_loader: DataLoader,
    lmbda: float,
    device: str,
    n_candidates: int = 40,
    threshold_range: Tuple[float, float] = (0.0, 0.95),
    verbose: bool = True,
) -> Tuple[float, List[Tuple[float, float, float, float]]]:
    """
    Grid-search the pruning threshold ε that minimises R + λD on val_loader.

    For each candidate ε:
      1. Temporarily zero channels with s_y < ε  (non-destructive).
      2. Evaluate RD.
      3. Restore original scores.

    Args:
        model:          GamePrunableCheng2020Attn (game-trained, eval-mode OK)
        val_loader:     small validation DataLoader (e.g., 100–500 images)
        lmbda:          RD tradeoff λ matching the quality level used in training
        device:         "cuda" or "cpu"
        n_candidates:   number of ε values to try
        threshold_range: (min_eps, max_eps) search interval
        verbose:        print per-candidate results

    Returns:
        best_eps:   the ε that achieves minimum RD-loss
        results:    list of (eps, bpp, psnr_dB, rd_loss) for each candidate
    """
    s_backup = model._s_y.data.clone()
    s_cpu = model.s_y.detach().cpu()
    candidates = torch.linspace(threshold_range[0], threshold_range[1], n_candidates).tolist()

    best_eps, best_rd = 0.0, float("inf")
    results: List[Tuple[float, float, float, float]] = []

    if verbose:
        print(f"\nPTS search  λ={lmbda}  candidates={n_candidates}")
        print(f"{'ε':>6}  {'active':>6}  {'bpp':>7}  {'PSNR':>8}  {'RD-loss':>10}")
        print("-" * 46)

    for eps in candidates:
        # Temporarily apply threshold
        with torch.no_grad():
            mask = (s_cpu >= eps).float().to(model._s_y.device)
            model._s_y.data = s_backup * mask

        bpp, psnr, rd = evaluate_rd(model, val_loader, lmbda, device)
        n_active = model.n_active(threshold=max(eps, 1e-3))
        results.append((eps, bpp, psnr, rd))

        if verbose:
            marker = " ◀" if rd < best_rd else ""
            print(
                f"{eps:6.3f}  {n_active:6d}  {bpp:7.4f}  {psnr:7.2f}dB  "
                f"{rd:10.6f}{marker}"
            )

        if rd < best_rd:
            best_rd = rd
            best_eps = eps

    # Restore original scores
    with torch.no_grad():
        model._s_y.data = s_backup

    if verbose:
        n_pruned = int((s_cpu < best_eps).sum().item())
        print(f"\nBest ε={best_eps:.3f}  pruned={n_pruned}/{s_cpu.numel()}  "
              f"rd={best_rd:.6f}")

    return best_eps, results


def multi_quality_search(
    model,
    val_loader: DataLoader,
    lambda_list: List[float],
    device: str,
    **search_kwargs,
) -> dict:
    """
    Run PTS search for multiple quality levels (λ values).

    Returns:
        dict mapping lmbda → (best_eps, results)
    """
    return {
        lmbda: search_threshold(model, val_loader, lmbda, device, **search_kwargs)
        for lmbda in lambda_list
    }
