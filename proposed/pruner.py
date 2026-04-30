"""
GamePruner: game-theoretic participation score updater for LIC channel pruning.

Adapts "Pruning as a Game: Equilibrium-Driven Sparsification of Neural Networks"
(arXiv:2512.22106) to learned image compression with three key modifications:

1. RD-aware benefit:
   The original paper uses a task-agnostic loss. We use R + λD so the benefit
   signal reflects both rate and distortion jointly.

2. Feature-space competition:
   The original paper measures channel similarity as a weight-space dot product
   ⟨θ_i, θ_j⟩. For LIC, we use the latent-space correlation ⟨y_i, y_j⟩ which
   directly captures whether two latent channels carry redundant information
   about the source image — a more meaningful metric for compression.

3. Activation-space gating:
   Rather than gating weights (θ̃_i = s_i · θ_i), we gate the output of g_a:
       y_gated = y ⊙ s_y
   The gradient ∂L_RD/∂s_i = Σ_{b,h,w} (∂L_RD/∂y_gated_{b,i,h,w}) · y_raw_{b,i,h,w}
   = ⟨∂L_RD/∂y_gated_i, y_raw_i⟩, exactly what autograd gives in _s_y.grad.

Utility function for channel i:
    U_i(s_i, s_{-i}) = B_i − C_i

    B_i = −α · ∂L_RD/∂s_i          (reward: how much channel i reduces R+λD)

    C_i =   β · ‖y_raw_i‖² · s_i²          (L2 magnitude penalty)
          + γ · |s_i|                        (L1 sparsity pressure)
          + η · s_i · Σ_{j≠i} s_j · G[i,j]  (feature competition, G = gram of y_raw)

    ∂C_i/∂s_i = 2β · ‖y_raw_i‖² · s_i      (L2 gradient)
              + γ · sign(s_i)                (L1 gradient)
              + η · Σ_{j≠i} s_j · G[i,j]    (competition gradient)

Update rule (projected gradient ascent):
    s_i ← Proj_{[0,1]}( s_i + η_s · ∂U_i/∂s_i )

Sign convention for benefit:
    ∂L_RD/∂s_i < 0  ⟹  increasing s_i reduces loss  ⟹  channel i is useful
    benefit_grad = −α · ∂L_RD/∂s_i > 0                ⟹  s_i increases ✓

Reference hyperparameters from arXiv:2512.22106 (MNIST experiments):
    alpha=1, beta∈[0.05, 0.5], gamma∈[0, 0.05], eta_s=0.001
    For LIC, start with smaller beta/gamma and tune to target sparsity.
"""

from __future__ import annotations

import torch


class GamePruner:
    """
    Manages game-theoretic participation score updates for a
    GamePrunableCheng2020Attn model.

    The model's _s_y parameter is NOT included in any optimizer; this class
    performs the update directly via projected gradient ascent.

    Args:
        model:   GamePrunableCheng2020Attn instance
        alpha:   benefit scaling — controls sensitivity of reward signal
        beta:    L2 magnitude cost — penalises large-magnitude redundant channels
        gamma:   L1 sparsity pressure — baseline pruning drive
        eta:     competition strength — penalises correlated channel pairs
        eta_s:   step size for the s_y update
    """

    def __init__(
        self,
        model,
        alpha: float = 1.0,
        beta: float = 0.05,
        gamma: float = 0.005,
        eta: float = 0.001,
        eta_s: float = 0.001,
    ):
        self.model = model
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.eta = eta
        self.eta_s = eta_s

    # ------------------------------------------------------------------
    # Individual gradient components
    # ------------------------------------------------------------------

    def _benefit_grad(self, s_grad_from_loss: torch.Tensor) -> torch.Tensor:
        """
        −α · ∂L_RD/∂s_i

        s_grad_from_loss is model._s_y.grad computed by the backward pass of
        the RD loss. Negating it converts the minimisation gradient into a
        reward/benefit signal for utility maximisation.
        """
        return -self.alpha * s_grad_from_loss

    def _l2_cost_grad(self, y_raw: torch.Tensor) -> torch.Tensor:
        """
        2β · ‖y_raw_i‖² · s_i  (gradient of β · ‖y_raw_i‖² · s_i² w.r.t. s_i).

        Uses pre-gate latent so magnitude is independent of current s values.
        Normalised by B·H·W to keep scale consistent across batch / resolution.
        """
        s = self.model.s_y.detach()                             # [N]
        B, N, H, W = y_raw.shape
        norm_sq = (y_raw * y_raw).sum(dim=(0, 2, 3)) / (B * H * W)  # [N]
        return 2.0 * self.beta * norm_sq * s

    def _l1_cost_grad(self) -> torch.Tensor:
        """γ · sign(s_i)  (gradient of γ · |s_i| w.r.t. s_i)."""
        return self.gamma * self.model.s_y.detach().sign()

    def _competition_grad(self, y_raw: torch.Tensor) -> torch.Tensor:
        """
        η · Σ_{j≠i} s_j · ⟨y_raw_i, y_raw_j⟩ / (B·H·W)

        Gram matrix G[i,j] = ⟨y_raw_i, y_raw_j⟩ / (B·H·W) measures the
        average spatial correlation between latent channels i and j.

        Using y_raw (pre-gate) instead of y_gated ensures competition reflects
        the intrinsic channel similarity regardless of current s values —
        prevents the trivially low competition for nearly-pruned channels.

        Complexity: O(N² · B·H·W) — for N=192, B=16, H=W=16 this is ~6M mults,
        well within a forward pass budget.
        """
        if self.eta == 0.0:
            return torch.zeros(y_raw.shape[1], device=y_raw.device)

        s = self.model.s_y.detach()                              # [N]
        B, N, H, W = y_raw.shape

        # [N, B·H·W]  →  Gram [N, N]
        y_flat = y_raw.reshape(B * H * W, N)                     # [B·H·W, N]
        gram = (y_flat.t() @ y_flat) / (B * H * W)              # [N, N]

        # Weighted sum over all j, then subtract self-interaction (j == i)
        comp = (s.unsqueeze(0) * gram).sum(dim=1) - s * gram.diagonal()  # [N]
        return self.eta * comp

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(
        self,
        s_grad_from_loss: torch.Tensor,
        y_raw: torch.Tensor,
    ) -> None:
        """
        One projected gradient ascent step on the per-channel utility U_i.

        Called once per training iteration, after:
          1. loss.backward()    — fills model._s_y.grad
          2. net_optimizer.step() — updates all network weights (not _s_y)
          3. aux_optimizer.step() — updates entropy bottleneck

        Args:
            s_grad_from_loss: [N] gradient ∂L_RD/∂s_y from autograd.
                              Equal to model._s_y.grad (caller should pass a
                              clone in case .zero_grad() follows).
            y_raw:  [B, N, H', W'] pre-gate latent from forward output
                    (must be on the same device as model._s_y).
        """
        benefit = self._benefit_grad(s_grad_from_loss)
        cost = (
            self._l2_cost_grad(y_raw)
            + self._l1_cost_grad()
            + self._competition_grad(y_raw)
        )

        grad_U = benefit - cost  # [N]

        self.model._s_y.data.add_(self.eta_s * grad_U)
        self.model._s_y.data.clamp_(0.0, 1.0)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def grad_components(
        self,
        s_grad_from_loss: torch.Tensor,
        y_raw: torch.Tensor,
    ) -> dict:
        """
        Return each gradient component as a dict (for logging / ablation).
        All tensors are detached [N] vectors on CPU.
        """
        b = self._benefit_grad(s_grad_from_loss).cpu()
        l2 = self._l2_cost_grad(y_raw).cpu()
        l1 = self._l1_cost_grad().cpu()
        comp = self._competition_grad(y_raw).cpu()
        return {
            "benefit": b,
            "l2_cost": l2,
            "l1_cost": l1,
            "competition": comp,
            "grad_U": (b - l2 - l1 - comp),
        }
