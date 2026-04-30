"""
GamePrunableCheng2020Attn: cheng2020-attn with game-theoretic channel pruning.

Adds per-latent-channel participation scores s_y ∈ [0,1]^N that gate the
latent representation y produced by the analysis transform g_a:

    y_gated = y ⊙ s_y      (broadcast over batch and spatial dims)

When s_y[i] → 0, latent channel i carries zero information and consumes zero
bits. The scores are learned externally by GamePruner (not by any optimizer),
and a quality-aware threshold ε is found by the PTS search.

Design choice — latent-channel gating (vs. weight-space gating):
  The most principled LIC-specific pruning unit is the latent channel because
  each channel directly maps to coding cost and reconstruction quality.
  Gating at the latent level is equivalent to structured pruning of the last
  conv layer in g_a and first blocks in g_s, but without architectural surgery
  at training time. Structural removal can follow as a post-processing step.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from compressai.models.waseda import Cheng2020Attention


class GamePrunableCheng2020Attn(Cheng2020Attention):
    """
    Cheng2020Attention extended with learnable latent-channel participation
    scores for equilibrium-driven sparsification.

    Args:
        N: number of feature/latent channels (default 192)

    Extra parameter:
        _s_y: [N] raw (unclamped) participation scores, initialised to 1.
              Accessed via the `s_y` property which clamps to [0, 1].

    Forward output keys (in addition to standard CompressAI keys):
        y_raw: [B, N, H', W'] pre-gate latent — returned during training only,
               used by GamePruner to compute competition and L2-cost terms.
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)
        # Raw (unclamped) participation scores — updated by GamePruner, not
        # included in any optimizer parameter group.
        self._s_y = nn.Parameter(torch.ones(N))

    @property
    def s_y(self) -> torch.Tensor:
        """Participation scores projected onto [0, 1]."""
        return self._s_y.clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # Pruning helpers
    # ------------------------------------------------------------------

    def n_active(self, threshold: float = 0.01) -> int:
        """Number of channels with s_y >= threshold."""
        with torch.no_grad():
            return int((self.s_y >= threshold).sum().item())

    def apply_threshold(self, threshold: float) -> None:
        """
        Hard-zero participation scores below `threshold` (irreversible).
        Call this after PTS search to obtain the pruned model before finetune.
        """
        with torch.no_grad():
            self._s_y.data.mul_((self.s_y >= threshold).float())

    def sparsity_summary(self, threshold: float = 0.01) -> dict:
        """Return a dict with basic sparsity statistics."""
        s = self.s_y.detach().cpu()
        return {
            "n_active": int((s >= threshold).sum().item()),
            "n_total": s.numel(),
            "sparsity": float((s < threshold).float().mean().item()),
            "s_min": float(s.min().item()),
            "s_max": float(s.max().item()),
            "s_mean": float(s.mean().item()),
        }

    # ------------------------------------------------------------------
    # Weight loading from pretrained CompressAI model
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, quality: int, metric: str = "mse") -> "GamePrunableCheng2020Attn":
        """
        Initialise from a CompressAI pretrained cheng2020-attn checkpoint.
        N is auto-detected from the pretrained state dict (128 for quality 1-3,
        192 for quality 4-6). The _s_y scores are initialised to 1 (full participation).

        Args:
            quality: CompressAI quality level 1-6
            metric:  "mse" or "ms-ssim"
        """
        from compressai.zoo import cheng2020_attn as _pretrained
        ref = _pretrained(quality=quality, metric=metric, pretrained=True)
        ref_sd = ref.state_dict()

        # Detect N from first conv layer in g_a
        N = ref_sd["g_a.0.conv1.weight"].shape[0]

        model = cls(N=N)
        model_sd = model.state_dict()

        # Load all matching keys (excludes _s_y which is new in this class)
        matched = {k: v for k, v in ref_sd.items() if k in model_sd}
        model_sd.update(matched)
        model.load_state_dict(model_sd)
        print(f"[from_pretrained] loaded {len(matched)}/{len(model_sd)} param tensors "
              f"from cheng2020-attn quality={quality} metric={metric} N={N}")
        return model

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> dict:
        y = self.g_a(x)                             # [B, N, H/16, W/16]
        s = self.s_y                                # [N], in [0, 1]
        y_gated = y * s.view(1, -1, 1, 1)           # gate latent channels

        z = self.h_a(y_gated)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        params = self.h_s(z_hat)

        y_hat = self.gaussian_conditional.quantize(
            y_gated, "noise" if self.training else "dequantize"
        )
        ctx_params = self.context_prediction(y_hat)
        gaussian_params = self.entropy_parameters(
            torch.cat((params, ctx_params), dim=1)
        )
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        _, y_likelihoods = self.gaussian_conditional(
            y_gated, scales_hat, means=means_hat
        )
        x_hat = self.g_s(y_hat)

        out = {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }
        # y_raw is used by GamePruner for competition / L2-cost computation.
        # Detached to avoid holding the computational graph beyond the forward.
        if self.training:
            out["y_raw"] = y.detach()
        return out
