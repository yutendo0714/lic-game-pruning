"""
RD-Aware Game-Theoretic Channel Importance Learning.

Theory
──────
Each channel i in h_a / h_s is a strategic player with participation s_i ∈ [0,1].
The player maximises its utility  U_i = B_i − C_i.

Benefit (RD-aware)
    After  loss.backward()  the gradient  ∂L_RD/∂s_i  is available in
    mask.s.grad.  This gradient already encodes λ: at high quality (large λ)
    distortion dominates, so channels that strongly reduce distortion have large
    |∂L/∂s_i|.  The benefit of keeping channel i is therefore:

        B_i = −∂L_RD/∂s_i          (the sign means: if increasing s_i helps
                                      the network → gradient is negative → B_i > 0)

Cost
    C_i = β · ‖w_i‖²_F · s_i²     (L2 weight-norm cost  — prefers small weights)
        + γ · s_i                   (L1 sparsity pressure)
        + η · s_i · Comp_i          (competition with correlated channels)
        + α_F · s_i                 (normalised FLOPs cost)

    Comp_i (LIC-specific, h_a only)
        = Σ_{j≠i} s_j · cos_sim(z̄_i, z̄_j)
    where z̄_i is the spatial-mean feature of channel i in the hyperprior latent z.
    Correlated channels in z compete: if two channels carry similar information,
    one of them will be pruned.

Update rule (projected gradient ascent on U):
    ∂U_i/∂s_i = −∂L_RD/∂s_i
               − 2β · ‖w_i‖²_F · s_i
               − γ
               − η · Comp_i
               − α_F

    s_i ← clip( s_i + η_s · ∂U_i/∂s_i,  0, 1 )

Reference: "Pruning as a Game: Equilibrium-Driven Sparsification of Neural Networks"
           arXiv:2512.22106 — adapted for Learned Image Compression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ChannelMask, PrunableCheng2020


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GameConfig:
    """Hyperparameters for game-based importance learning.

    Tune beta / gamma / eta to control the target sparsity.

    Attributes:
        beta:      L2 weight-norm cost coefficient.
        gamma:     L1 sparsity pressure.
        eta:       Competition term strength (h_a channels only).
        alpha_F:   FLOPs cost (uniform per channel).
        eta_s:     Step size for the projected-gradient-ascent update on s_i.
        grad_clip: Clip |∂L/∂s_i| before the update (prevents instability).
    """
    beta:      float = 1e-2
    gamma:     float = 1e-3
    eta:       float = 1e-2
    alpha_F:   float = 1e-3
    eta_s:     float = 1e-2
    grad_clip: float = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# GamePruner
# ─────────────────────────────────────────────────────────────────────────────

class GamePruner:
    """Applies game-theoretic participation updates to a PrunableCheng2020.

    Call step() once per training iteration, *after* loss.backward(), to update
    all s_i via projected gradient ascent.

    Args:
        model:   A PrunableCheng2020 whose mask.s.grad will be used.
        config:  GameConfig controlling the cost coefficients.
        lmbda:   The RD Lagrange multiplier for the current quality level.
                 (Informational; the λ-weighting is already embedded in the
                 loss gradients from the forward/backward pass.)

    Example::

        pruner = GamePruner(model, GameConfig(), lmbda=0.013)

        for batch in train_loader:
            optimizer.zero_grad()
            out = model(batch)
            loss = criterion(out, batch)["loss"]
            loss.backward()

            # latent z for the competition term (detached — no extra backward)
            with torch.no_grad():
                z = model.h_a(model.g_a(batch))
            pruner.step(latent_z=z)

            optimizer.step()
            model.aux_loss().backward(); aux_optimizer.step()
    """

    def __init__(
        self,
        model: PrunableCheng2020,
        config: GameConfig,
        lmbda: float,
    ) -> None:
        self.model  = model
        self.cfg    = config
        self.lmbda  = lmbda
        # Pre-cache the conv/subpel layers that feed each ChannelMask
        self._ha_conv_layers = _output_layers(model.h_a.base)
        self._hs_conv_layers = _output_layers(model.h_s.base)

    # ── public ────────────────────────────────────────────────────────────

    def step(self, latent_z: Optional[torch.Tensor] = None) -> dict:
        """One projected-gradient-ascent step on all participation variables.

        Must be called *after* loss.backward() so that mask.s.grad is filled.

        Args:
            latent_z: Hyperprior latent z = h_a(g_a(x)), shape [B, C, H, W].
                      Used for the LIC-specific competition term (h_a masks only).
                      If None the competition term is skipped.

        Returns:
            Dict with "utility_grad_norm" list (one value per mask) for logging.
        """
        cfg   = self.cfg
        masks = self.model.all_masks()
        convs = self._ha_conv_layers + self._hs_conv_layers
        n_ha  = len(self.model.h_a.masks)

        stats: dict = {"utility_grad_norm": []}

        for idx, mask in enumerate(masks):
            s      = mask.s.detach().clamp(0.0, 1.0)
            n      = len(s)
            device = s.device

            # ── benefit: −∂L_RD/∂s_i ────────────────────────────────────
            if mask.s.grad is not None:
                b_grad = -mask.s.grad.detach().clamp(-cfg.grad_clip, cfg.grad_clip)
            else:
                b_grad = torch.zeros(n, device=device)

            # ── L2 cost: 2β‖w_i‖²_F · s_i ──────────────────────────────
            conv = convs[idx] if idx < len(convs) else None
            w_sq = _channel_w_sq(conv, n, device)
            l2   = 2.0 * cfg.beta * w_sq * s

            # ── L1 cost: γ ───────────────────────────────────────────────
            l1 = cfg.gamma * torch.ones(n, device=device)

            # ── competition (h_a masks only, using latent z) ─────────────
            if latent_z is not None and idx < n_ha:
                comp = self._competition(mask, latent_z)
            else:
                comp = torch.zeros(n, device=device)

            # ── FLOPs cost: α_F ──────────────────────────────────────────
            flops = cfg.alpha_F * torch.ones(n, device=device)

            # ── utility gradient ∂U/∂s_i ─────────────────────────────────
            util_grad = b_grad - l2 - l1 - cfg.eta * comp - flops
            stats["utility_grad_norm"].append(util_grad.norm().item())

            # ── projected gradient ascent: s_i ← clip(s_i + η_s·∂U/∂s_i, 0,1)
            mask.s.data.copy_((s + cfg.eta_s * util_grad).clamp(0.0, 1.0))

            if mask.s.grad is not None:
                mask.s.grad.zero_()

        return stats

    # ── private ───────────────────────────────────────────────────────────

    def _competition(
        self,
        mask: ChannelMask,
        latent_z: torch.Tensor,
    ) -> torch.Tensor:
        """Comp_i = Σ_{j≠i} s_j · cos_sim(z̄_i, z̄_j)

        Computes pairwise cosine similarity of mean feature activations over the
        batch and spatial dimensions, then weights by the current participation.
        Complexity: O(C²) — acceptable for C=192 in the hyperprior.
        """
        s = mask.participation                          # [C_mask]
        n = len(s)
        _, C_z, _, _ = latent_z.shape
        C = min(n, C_z)

        # Mean feature per channel: [C, H*W]
        f      = latent_z[:, :C].detach().mean(0).flatten(1)
        f_norm = F.normalize(f, p=2, dim=1, eps=1e-8)  # [C, H*W]
        sim    = f_norm @ f_norm.T                      # [C, C] cosine similarities

        s_c = s[:C].to(sim.device)
        # Comp_i = (s @ sim)[i] − s_i (diagonal = 1 for normalised vectors)
        comp = (s_c @ sim) - s_c * sim.diagonal()       # [C]

        if n > C:
            comp = torch.cat([comp, torch.zeros(n - C, device=comp.device)])
        return comp


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _output_layers(base_seq: nn.Sequential) -> list[nn.Module]:
    """Return the conv / subpel layers whose output is followed by a mask."""
    from .model import _out_channels
    return [layer for layer in base_seq if _out_channels(layer) is not None]


def _channel_w_sq(
    conv_layer: Optional[nn.Module],
    n: int,
    device: torch.device,
) -> torch.Tensor:
    """Return per-output-channel ‖w_i‖²_F for the last Conv2d in conv_layer."""
    last_conv: Optional[nn.Conv2d] = None
    if conv_layer is not None:
        for m in conv_layer.modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m
    if last_conv is None:
        return torch.ones(n, device=device)
    w = last_conv.weight.detach()           # [out_ch, in_ch, kH, kW]
    sq = w.pow(2).sum(dim=(1, 2, 3))       # [out_ch]
    if len(sq) >= n:
        return sq[:n].to(device)
    return torch.ones(n, device=device)
