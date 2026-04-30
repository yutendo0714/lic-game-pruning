"""
PrunableCheng2020: channel-level pruning mask layer on top of Cheng2020Attention.

Background
──────────
PTS-LIC (VCIP 2023) showed that the hyperprior (h_a / h_s) in Cheng2020 is
highly over-parameterised.  We extend this by introducing a learnable per-
channel participation variable  s_i ∈ [0, 1]  after every Conv2d output in
h_a and h_s.  These variables are later learned via the game-theoretic pruner
(pruner.py) and thresholded by the quality-aware PTS search (pts.py).

Model creation
──────────────
    # From compressai zoo (recommended — uses official pretrained weights)
    model = PrunableCheng2020.from_quality(quality=4, pretrained=True)

    # From a previously saved pruning checkpoint
    model = PrunableCheng2020.from_checkpoint("checkpoint_game.pth.tar")

Architecture detail
───────────────────
h_a  (hyperprior encoder, 5 Conv2d layers, all N channels):
    Conv2d → [ChannelMask] → LeakyReLU → … (×5 convs)

h_s  (hyperprior decoder, 5 output layers — 3 Conv2d + 2 subpel_conv):
    output channels: [N, N, 3N/2, 3N/2, 2N]
    Each output layer is followed by a ChannelMask.

Because MaskedHyper replaces self.h_a / self.h_s in-place, the parent-class
forward(), compress(), and decompress() use the masked versions automatically.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from compressai.models import Cheng2020Attention
from compressai.zoo import cheng2020_attn


# ─────────────────────────────────────────────────────────────────────────────
# ChannelMask
# ─────────────────────────────────────────────────────────────────────────────

class ChannelMask(nn.Module):
    """Learnable per-channel participation variable s_i ∈ [0, 1].

    s is stored as an unclamped nn.Parameter; clamping to [0,1] happens inside
    forward() so gradients still flow.  The GamePruner reads mask.s.grad to
    compute the benefit term, then updates s via projected gradient ascent.
    """

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.s = nn.Parameter(torch.ones(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.s.clamp(0.0, 1.0).view(1, -1, 1, 1)

    @property
    def participation(self) -> torch.Tensor:
        """Detached s_i values clamped to [0, 1] — safe for logging / math."""
        return self.s.detach().clamp(0.0, 1.0)

    def hard_prune(self, threshold: float) -> None:
        """Zero-out channels whose participation falls below threshold."""
        with torch.no_grad():
            self.s.data.clamp_(0.0, 1.0)
            self.s.data[self.s.data < threshold] = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# MaskedHyper: wraps h_a or h_s with ChannelMasks
# ─────────────────────────────────────────────────────────────────────────────

class MaskedHyper(nn.Module):
    """Wraps an h_a or h_s Sequential, inserting a ChannelMask after every
    Conv2d (or subpel_conv Sequential) output.

    Subpel conv is detected as a 2-child Sequential [Conv2d, PixelShuffle].
    After PixelShuffle(r), output channels = Conv2d.out_channels // r².
    """

    def __init__(self, base: nn.Sequential) -> None:
        super().__init__()
        self.base = base

        masks: list[ChannelMask] = []
        active: set[int] = set()

        for i, layer in enumerate(base):
            out_ch = _out_channels(layer)
            if out_ch is not None:
                masks.append(ChannelMask(out_ch))
                active.add(i)

        self.masks = nn.ModuleList(masks)
        self._active = active               # indices where a mask is applied

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask_idx = 0
        for i, layer in enumerate(self.base):
            x = layer(x)
            if i in self._active:
                x = self.masks[mask_idx](x)
                mask_idx += 1
        return x

    def hard_prune(self, threshold: float) -> None:
        for m in self.masks:
            m.hard_prune(threshold)

    def sparsity(self, threshold: float) -> dict:
        total  = sum(len(m.s) for m in self.masks)
        pruned = sum((m.participation < threshold).sum().item() for m in self.masks)
        return {"total": total, "pruned": pruned,
                "ratio": pruned / max(total, 1)}


def _out_channels(layer: nn.Module) -> int | None:
    """Return output channel count for layers we want to mask, else None."""
    if isinstance(layer, nn.Conv2d):
        return layer.out_channels
    if isinstance(layer, nn.Sequential):
        children = list(layer.children())
        # subpel_conv pattern: [Conv2d, PixelShuffle]
        if (len(children) == 2
                and isinstance(children[0], nn.Conv2d)
                and isinstance(children[1], nn.PixelShuffle)):
            r = children[1].upscale_factor
            return children[0].out_channels // (r * r)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# PrunableCheng2020
# ─────────────────────────────────────────────────────────────────────────────

# quality (1-6) → N, matching compressai zoo
_QUALITY_TO_N = {1: 128, 2: 128, 3: 128, 4: 192, 5: 192, 6: 192}


class PrunableCheng2020(Cheng2020Attention):
    """Cheng2020Attention with learnable channel participation masks on h_a / h_s.

    The masks are initialised to 1 (all channels fully active).  The model is
    functionally identical to the base class until the GamePruner updates the
    mask values.  No overrides of forward() / compress() / decompress() are
    needed because self.h_a and self.h_s are replaced by MaskedHyper objects
    whose __call__ is transparent to the parent.

    Typical workflow:
        model = PrunableCheng2020.from_quality(quality=4, pretrained=True)
        pruner = GamePruner(model, GameConfig(), lmbda=0.013)
        # … training loop: pruner.step() after each loss.backward() …
        pts = PTSSearch(model, val_loader, device)
        result = pts.search(lmbda=0.013)
        model.apply_threshold(result["best_threshold"])
        # … fine-tuning …
    """

    def __init__(self, N: int = 192) -> None:
        super().__init__(N=N)
        self.h_a = MaskedHyper(self.h_a)
        self.h_s = MaskedHyper(self.h_s)

    # ── convenience ───────────────────────────────────────────────────────

    def all_masks(self) -> list[ChannelMask]:
        return list(self.h_a.masks) + list(self.h_s.masks)

    def apply_threshold(self, threshold: float) -> None:
        """Hard-prune: zero s_i for any channel with participation < threshold."""
        self.h_a.hard_prune(threshold)
        self.h_s.hard_prune(threshold)

    def get_sparsity(self, threshold: float = 0.5) -> dict:
        ha = self.h_a.sparsity(threshold)
        hs = self.h_s.sparsity(threshold)
        total  = ha["total"]  + hs["total"]
        pruned = ha["pruned"] + hs["pruned"]
        return {
            "h_a":   ha,
            "h_s":   hs,
            "total": {"total": total, "pruned": pruned,
                      "ratio": pruned / max(total, 1)},
        }

    def freeze_masks(self) -> None:
        """Freeze participation params (e.g. during fine-tuning)."""
        for m in self.all_masks():
            m.s.requires_grad_(False)

    def unfreeze_masks(self) -> None:
        for m in self.all_masks():
            m.s.requires_grad_(True)

    def mask_summary(self) -> str:
        lines = []
        for prefix, mh in [("h_a", self.h_a), ("h_s", self.h_s)]:
            for i, mask in enumerate(mh.masks):
                s = mask.participation
                lines.append(
                    f"  {prefix}[{i}]  ch={len(s):4d}"
                    f"  mean={s.mean():.3f}"
                    f"  min={s.min():.3f}"
                    f"  <0.3: {(s<0.3).float().mean()*100:.1f}%"
                )
        return "\n".join(lines)

    # ── class methods for creation / loading ──────────────────────────────

    @classmethod
    def from_quality(
        cls,
        quality: int,
        pretrained: bool = True,
        device: str = "cpu",
    ) -> "PrunableCheng2020":
        """Build from compressai zoo quality level (1–6).

        Downloads pretrained weights if pretrained=True (cached by compressai).

        Args:
            quality:   Quality level 1–6.  Levels 1–3 use N=128; 4–6 use N=192.
            pretrained: Load official compressai pretrained weights.
            device:    Where to place the model.
        """
        # Load base model (handles weight download automatically)
        base = cheng2020_attn(quality=quality, pretrained=pretrained)
        N = _QUALITY_TO_N.get(quality, base.h_a[0].out_channels)

        # Build prunable model
        model = cls(N=N)

        # Remap state dict: "h_a.X" → "h_a.base.X" (MaskedHyper adds .base.)
        model._load_base_state_dict(base.state_dict())
        return model.to(device)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        quality: int | None = None,
        device: str = "cpu",
    ) -> "PrunableCheng2020":
        """Load a pruning checkpoint saved by proposed2/train.py.

        The checkpoint must contain at least a "state_dict" key.  If "quality"
        is stored in the checkpoint it is used to determine N automatically.
        """
        ckpt = torch.load(path, map_location=device)
        q = quality or ckpt.get("quality")
        N = _QUALITY_TO_N.get(q, 192)  # fall back to 192 if unknown
        model = cls(N=N)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        return model.to(device)

    def _load_base_state_dict(self, base_sd: dict) -> None:
        """Load a plain Cheng2020Attention state dict, remapping h_a/h_s keys."""
        remapped: dict[str, torch.Tensor] = {}
        for k, v in base_sd.items():
            if k.startswith("h_a."):
                remapped["h_a.base." + k[4:]] = v
            elif k.startswith("h_s."):
                remapped["h_s.base." + k[4:]] = v
            else:
                remapped[k] = v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        non_mask_missing = [k for k in missing if ".masks." not in k]
        if non_mask_missing:
            print(f"[PrunableCheng2020] Missing non-mask keys: {non_mask_missing}")
        if unexpected:
            print(f"[PrunableCheng2020] Unexpected keys: {unexpected}")
