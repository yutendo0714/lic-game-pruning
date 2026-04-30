"""
RD-Aware Equilibrium Pruning with Quality-Aware Thresholding — Training Script.

Pipeline (4 stages):
    1. Load pretrained Cheng2020Attention (compressai zoo, quality 1–6).
    2. Game-based importance learning  — jointly train network weights + s_i.
    3. PTS threshold search            — quality-aware ε*(λ) per quality level.
    4. Fine-tune                       — standard RD optimisation after hard pruning.

Based on the compressai example training script (examples/train.py) with
ReduceLROnPlateau scheduler and the compressai RateDistortionLoss / optimizer.

Usage examples
──────────────
# Full pipeline (recommended — uses official pretrained weights):
python -m proposed2.train \\
    --quality 4 \\
    -d /dpl/datasets/openimages/open-images-v6/train/data \\
    --val-dataset /path/to/kodak \\
    --lambda 0.013 \\
    --game-epochs 20 --finetune-epochs 30 \\
    --save-dir checkpoints/pruned/

# Resume game training from checkpoint:
python -m proposed2.train \\
    --quality 4 --lambda 0.013 \\
    -d /dpl/datasets/... --val-dataset /path/to/kodak \\
    --game-checkpoint checkpoints/pruned/q4_lmbda0.013/game_latest.pth.tar

# Skip game training (use existing game checkpoint) + PTS + finetune:
python -m proposed2.train \\
    --quality 4 --lambda 0.013 \\
    -d /dpl/datasets/... --val-dataset /path/to/kodak \\
    --game-checkpoint checkpoints/pruned/q4_lmbda0.013/game_best.pth.tar \\
    --skip-game
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from torchvision import transforms

from compressai.datasets import ImageFolder
from compressai.losses import RateDistortionLoss
from compressai.optimizers import net_aux_optimizer

from .model import PrunableCheng2020
from .pruner import GameConfig, GamePruner
from .pts import PTSSearch


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    def __init__(self): self.val = self.avg = self.sum = self.count = 0.0
    def update(self, v, n=1):
        self.sum += v * n; self.count += n
        self.val = v; self.avg = self.sum / self.count


def _pad(x, p=64):
    h, w   = x.size(2), x.size(3)
    ph, pw = math.ceil(h/p)*p-h, math.ceil(w/p)*p-w
    return F.pad(x, (0, pw, 0, ph)), (ph, pw)


def _unpad(x, pad):
    ph, pw = pad
    return x[:,:,:x.size(2)-ph,:x.size(3)-pw] if (ph or pw) else x


def _make_optimizer(net: nn.Module, lr: float, aux_lr: float):
    """Use compressai's net_aux_optimizer to separate main / aux params."""
    conf = {
        "net": {"type": "Adam", "lr": lr},
        "aux": {"type": "Adam", "lr": aux_lr},
    }
    opts = net_aux_optimizer(net, conf)
    return opts["net"], opts["aux"]


def _save(state: dict, is_best: bool, path_latest: str, path_best: str) -> None:
    os.makedirs(os.path.dirname(path_latest), exist_ok=True)
    torch.save(state, path_latest)
    if is_best:
        torch.save(state, path_best)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: Game-based importance learning
# ─────────────────────────────────────────────────────────────────────────────

def game_train_epoch(
    model:         PrunableCheng2020,
    criterion:     RateDistortionLoss,
    loader:        DataLoader,
    optimizer:     optim.Optimizer,
    aux_optimizer: optim.Optimizer,
    pruner:        GamePruner,
    epoch:         int,
    clip_max_norm: float,
    log_interval:  int = 200,
) -> None:
    model.train()
    device = next(model.parameters()).device
    loss_m = AverageMeter()
    t0 = time.time()

    for i, batch in enumerate(loader):
        if batch is None: continue
        d = batch.to(device)

        optimizer.zero_grad()
        aux_optimizer.zero_grad()
        for m in model.all_masks():
            if m.s.grad is not None: m.s.grad.zero_()

        out   = model(d)
        out_c = criterion(out, d)
        out_c["loss"].backward()

        # Latent z for competition term (no extra backward needed)
        with torch.no_grad():
            z = model.h_a(model.g_a(d))

        pruner.step(latent_z=z)

        if clip_max_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()
        model.aux_loss().backward()
        aux_optimizer.step()

        loss_m.update(out_c["loss"].item())
        if (i+1) % log_interval == 0:
            sp  = model.get_sparsity(0.3)["total"]["ratio"]
            lr  = optimizer.param_groups[0]["lr"]
            print(
                f"[game] ep {epoch:3d}  step {i+1:5d}"
                f"  loss={loss_m.avg:.4f}"
                f"  bpp={out_c['bpp_loss'].item():.4f}"
                f"  mse={out_c['mse_loss'].item():.5f}"
                f"  sp@0.3={sp:.3f}"
                f"  lr={lr:.1e}"
                f"  {time.time()-t0:.0f}s"
            )
            t0 = time.time()


@torch.no_grad()
def game_val_epoch(
    model: PrunableCheng2020,
    loader: DataLoader,
    criterion: RateDistortionLoss,
    epoch: int,
) -> float:
    model.eval()
    device = next(model.parameters()).device
    loss_m = AverageMeter(); bpp_m = AverageMeter(); psnr_m = AverageMeter()

    for batch in loader:
        if batch is None: continue
        x = batch.to(device)
        N, _, H, W = x.size(); num_pixels = N*H*W

        x_pad, pad = _pad(x)
        out = model(x_pad); out["x_hat"] = _unpad(out["x_hat"], pad).clamp(0,1)

        bpp  = sum(torch.log(lk).sum() / (-math.log(2)*num_pixels)
                   for lk in out["likelihoods"].values()).item()
        mse  = F.mse_loss(out["x_hat"], x).item()
        psnr = -10*math.log10(mse+1e-12)
        loss_m.update(criterion(out, x)["loss"].item())
        bpp_m.update(bpp); psnr_m.update(psnr)

    sp = model.get_sparsity(0.3)["total"]["ratio"]
    s_all = torch.cat([m.participation for m in model.all_masks()])
    print(
        f"[game-val] ep {epoch:3d}"
        f"  loss={loss_m.avg:.4f}  bpp={bpp_m.avg:.4f}"
        f"  psnr={psnr_m.avg:.2f}dB  sp@0.3={sp:.3f}"
        f"  s∈[{s_all.min():.3f},{s_all.max():.3f}] mean={s_all.mean():.3f}"
    )
    return loss_m.avg


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4: Fine-tuning (standard RD, masks frozen)
# ─────────────────────────────────────────────────────────────────────────────

def finetune_train_epoch(
    model:         PrunableCheng2020,
    criterion:     RateDistortionLoss,
    loader:        DataLoader,
    optimizer:     optim.Optimizer,
    aux_optimizer: optim.Optimizer,
    epoch:         int,
    clip_max_norm: float,
    log_interval:  int = 200,
) -> None:
    model.train()
    device = next(model.parameters()).device
    loss_m = AverageMeter(); t0 = time.time()

    for i, batch in enumerate(loader):
        if batch is None: continue
        d = batch.to(device)
        optimizer.zero_grad(); aux_optimizer.zero_grad()
        out   = model(d)
        out_c = criterion(out, d)
        out_c["loss"].backward()
        if clip_max_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()
        model.aux_loss().backward(); aux_optimizer.step()

        loss_m.update(out_c["loss"].item())
        if (i+1) % log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[finetune] ep {epoch:3d}  step {i+1:5d}"
                f"  loss={loss_m.avg:.4f}  lr={lr:.1e}"
                f"  {time.time()-t0:.0f}s"
            )
            t0 = time.time()


@torch.no_grad()
def finetune_val_epoch(
    model: PrunableCheng2020,
    loader: DataLoader,
    criterion: RateDistortionLoss,
    epoch: int,
) -> float:
    model.eval()
    device = next(model.parameters()).device
    loss_m = AverageMeter(); bpp_m = AverageMeter(); psnr_m = AverageMeter()

    for batch in loader:
        if batch is None: continue
        x = batch.to(device)
        N, _, H, W = x.size(); num_pixels = N*H*W

        x_pad, pad = _pad(x)
        out = model(x_pad); out["x_hat"] = _unpad(out["x_hat"], pad).clamp(0,1)

        bpp  = sum(torch.log(lk).sum() / (-math.log(2)*num_pixels)
                   for lk in out["likelihoods"].values()).item()
        mse  = F.mse_loss(out["x_hat"], x).item()
        psnr = -10*math.log10(mse+1e-12)
        loss_m.update(criterion(out, x)["loss"].item())
        bpp_m.update(bpp); psnr_m.update(psnr)

    print(
        f"[finetune-val] ep {epoch:3d}"
        f"  loss={loss_m.avg:.4f}  bpp={bpp_m.avg:.4f}  psnr={psnr_m.avg:.2f}dB"
    )
    return loss_m.avg


# ─────────────────────────────────────────────────────────────────────────────
# Arguments
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv):
    p = argparse.ArgumentParser(
        description="RD-Aware Equilibrium Pruning for Cheng2020 (proposed2)"
    )

    # ── dataset ─────────────────────────────────────────────────────────
    p.add_argument("-d", "--dataset", required=True,
                   help="Training dataset root (ImageFolder-compatible)")
    p.add_argument("--val-dataset", required=True,
                   help="Validation / Kodak root (full-size images for PTS & eval)")
    p.add_argument("-n", "--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16,
                   help="Training batch size (compressai default: 16)")
    p.add_argument("--patch-size", type=int, nargs=2, default=(256, 256))

    # ── model ────────────────────────────────────────────────────────────
    p.add_argument("--quality", type=int, default=4, choices=range(1, 7),
                   help="Cheng2020 quality level 1–6 (1–3: N=128, 4–6: N=192)")
    p.add_argument("--lambda", dest="lmbda", type=float, default=0.013,
                   help="RD Lagrange multiplier matching the quality level.\n"
                        "Approx: q1→0.0018, q2→0.0035, q3→0.0067,\n"
                        "        q4→0.013,  q5→0.025,  q6→0.0483")

    # ── game training ────────────────────────────────────────────────────
    p.add_argument("--game-epochs", type=int, default=20)
    p.add_argument("--game-lr",     type=float, default=1e-4)
    p.add_argument("--game-aux-lr", type=float, default=1e-3)
    # Game cost hyperparameters
    p.add_argument("--beta",    type=float, default=1e-2,  help="L2 weight cost")
    p.add_argument("--gamma",   type=float, default=1e-3,  help="L1 sparsity")
    p.add_argument("--eta",     type=float, default=1e-2,  help="Competition weight")
    p.add_argument("--alpha-F", type=float, default=1e-3,  help="FLOPs cost")
    p.add_argument("--eta-s",   type=float, default=1e-2,  help="s_i step size")

    # ── PTS search ────────────────────────────────────────────────────────
    p.add_argument("--min-sparsity", type=float, default=0.0,
                   help="Minimum sparsity fraction for PTS candidates")
    p.add_argument("--threshold", type=float, default=None,
                   help="Skip PTS and use this fixed threshold")

    # ── fine-tuning ───────────────────────────────────────────────────────
    p.add_argument("--finetune-epochs",  type=int,   default=30)
    p.add_argument("--finetune-lr",      type=float, default=1e-5,
                   help="Fine-tune LR — compressai uses LR plateau annealing")
    p.add_argument("--finetune-aux-lr",  type=float, default=1e-3)

    # ── misc ──────────────────────────────────────────────────────────────
    p.add_argument("--clip-max-norm", type=float, default=1.0)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--save-dir",      type=str,   default="checkpoints/pruned",
                   help="Root directory for all checkpoints and results")
    p.add_argument("--cuda",          action="store_true", default=True)

    # ── control flow ──────────────────────────────────────────────────────
    p.add_argument("--game-checkpoint", type=str, default=None,
                   help="Resume or skip game training from this checkpoint")
    p.add_argument("--skip-game",     action="store_true",
                   help="Skip game training (requires --game-checkpoint)")
    p.add_argument("--skip-finetune", action="store_true",
                   help="Stop after PTS search (no fine-tuning)")

    return p.parse_args(argv)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(argv):
    args = parse_args(argv)
    print("Config:", json.dumps(vars(args), indent=2))

    if args.seed:
        torch.manual_seed(args.seed); random.seed(args.seed)

    device = torch.device(
        "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    save_dir = os.path.join(
        args.save_dir, f"q{args.quality}_lmbda{args.lmbda}"
    )
    os.makedirs(save_dir, exist_ok=True)

    # ── Data loaders ──────────────────────────────────────────────────
    train_loader = DataLoader(
        ImageFolder(
            args.dataset, split="train",
            transform=transforms.Compose([
                transforms.RandomCrop(args.patch_size),
                transforms.ToTensor(),
            ])
        ),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        ImageFolder(
            args.val_dataset, split="test",
            transform=transforms.ToTensor(),
        ),
        batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    criterion = RateDistortionLoss(lmbda=args.lmbda)

    # ── Stage 1+2: Load model ─────────────────────────────────────────
    if args.game_checkpoint:
        print(f"\n[Stage 1] Loading game checkpoint: {args.game_checkpoint}")
        model = PrunableCheng2020.from_checkpoint(
            args.game_checkpoint, quality=args.quality, device=str(device)
        )
    else:
        print(f"\n[Stage 1] Loading compressai pretrained quality={args.quality} …")
        model = PrunableCheng2020.from_quality(
            quality=args.quality, pretrained=True, device=str(device)
        )
    model.update()

    n_masks = len(model.all_masks())
    n_ch    = sum(len(m.s) for m in model.all_masks())
    print(f"  Masks: {n_masks}  Total maskable channels: {n_ch}")
    print(model.mask_summary())

    # ── Stage 2: Game training ────────────────────────────────────────
    if not args.skip_game:
        print(f"\n[Stage 2] Game-based importance learning ({args.game_epochs} epochs) …")

        game_cfg = GameConfig(
            beta=args.beta, gamma=args.gamma, eta=args.eta,
            alpha_F=args.alpha_F, eta_s=args.eta_s,
        )
        pruner = GamePruner(model, game_cfg, lmbda=args.lmbda)

        optimizer, aux_optimizer = _make_optimizer(
            model, args.game_lr, args.game_aux_lr
        )
        # ReduceLROnPlateau following compressai convention
        lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min")

        last_epoch = 0; best_loss = float("inf")
        if args.game_checkpoint:
            ckpt = torch.load(args.game_checkpoint, map_location=device)
            last_epoch = ckpt.get("epoch", 0) + 1
            best_loss  = ckpt.get("best_loss", float("inf"))
            if "optimizer" in ckpt:     optimizer.load_state_dict(ckpt["optimizer"])
            if "aux_optimizer" in ckpt: aux_optimizer.load_state_dict(ckpt["aux_optimizer"])
            if "lr_scheduler" in ckpt:  lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
            print(f"  Resumed from epoch {last_epoch}")

        for epoch in range(last_epoch, args.game_epochs):
            game_train_epoch(
                model, criterion, train_loader,
                optimizer, aux_optimizer, pruner, epoch, args.clip_max_norm,
            )
            val_loss = game_val_epoch(model, val_loader, criterion, epoch)
            lr_scheduler.step(val_loss)

            is_best  = val_loss < best_loss
            best_loss = min(val_loss, best_loss)
            state = {
                "epoch": epoch, "state_dict": model.state_dict(),
                "loss": val_loss, "best_loss": best_loss,
                "quality": args.quality, "lmbda": args.lmbda,
                "optimizer": optimizer.state_dict(),
                "aux_optimizer": aux_optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "args": vars(args),
            }
            _save(
                state, is_best,
                os.path.join(save_dir, "game_latest.pth.tar"),
                os.path.join(save_dir, "game_best.pth.tar"),
            )

        print(model.mask_summary())
        print("[Stage 2] Complete.")

    # ── Stage 3: PTS threshold search ─────────────────────────────────
    print(f"\n[Stage 3] PTS threshold search …")

    if args.threshold is not None:
        best_tau = args.threshold
        print(f"  Using fixed threshold τ={best_tau}")
    else:
        pts     = PTSSearch(model, val_loader, device,
                            min_sparsity=args.min_sparsity)
        result  = pts.search(lmbda=args.lmbda, verbose=True)
        best_tau = result["best_threshold"]
        with open(os.path.join(save_dir, "pts_results.json"), "w") as f:
            json.dump(result, f, indent=2)

    model.apply_threshold(best_tau)
    sp = model.get_sparsity(best_tau)
    print(f"  Hard pruning at τ={best_tau}:  {sp}")
    torch.save(
        {"state_dict": model.state_dict(), "threshold": best_tau,
         "quality": args.quality, "args": vars(args)},
        os.path.join(save_dir, "pruned.pth.tar"),
    )
    if args.skip_finetune:
        print("[Done] Pruning complete (fine-tuning skipped).")
        return

    # ── Stage 4: Fine-tuning ──────────────────────────────────────────
    print(f"\n[Stage 4] Fine-tuning ({args.finetune_epochs} epochs) …")

    model.freeze_masks()    # masks stay fixed during fine-tuning
    model.update()

    ft_opt, ft_aux = _make_optimizer(model, args.finetune_lr, args.finetune_aux_lr)
    ft_sched = optim.lr_scheduler.ReduceLROnPlateau(ft_opt, "min")
    best_ft  = float("inf")

    for epoch in range(args.finetune_epochs):
        finetune_train_epoch(
            model, criterion, train_loader,
            ft_opt, ft_aux, epoch, args.clip_max_norm,
        )
        val_loss = finetune_val_epoch(model, val_loader, criterion, epoch)
        ft_sched.step(val_loss)

        is_best = val_loss < best_ft
        best_ft = min(val_loss, best_ft)
        state = {
            "epoch": epoch, "state_dict": model.state_dict(),
            "loss": val_loss, "best_loss": best_ft,
            "threshold": best_tau, "quality": args.quality, "lmbda": args.lmbda,
            "optimizer": ft_opt.state_dict(),
            "aux_optimizer": ft_aux.state_dict(),
            "lr_scheduler": ft_sched.state_dict(),
            "args": vars(args),
        }
        _save(
            state, is_best,
            os.path.join(save_dir, "finetune_latest.pth.tar"),
            os.path.join(save_dir, "finetune_best.pth.tar"),
        )

    print(f"[Done] Pruned + fine-tuned model → {save_dir}/finetune_best.pth.tar")


if __name__ == "__main__":
    main(sys.argv[1:])
