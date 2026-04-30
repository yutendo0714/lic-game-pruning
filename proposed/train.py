"""
Training pipeline for RD-Aware Equilibrium Pruning with Quality-Aware Thresholding.

Four stages (run each independently with --stage):

  Stage 1  (dense)    Train a full cheng2020-attn baseline — OR load pretrained.
  Stage 2  (game)     Load a dense model, learn participation scores s_y via the
                      game-theoretic pruner (this is the main contribution).
  Stage 3  (pts)      Load a game-trained model, search the optimal threshold ε.
  Stage 4  (finetune) Load the threshold-applied model, fine-tune to recover RD.

Typical workflow:

    # Start from CompressAI pretrained cheng2020-attn quality=4
    python -m proposed.train \\
        --stage game \\
        --pretrained_quality 4 \\
        --lmbda 0.015 \\
        --dataset /dpl/datasets/vimeo_septuplet/sequences \\
        --epochs 50 \\
        --save_dir runs/game_q4 \\
        --cuda

    python -m proposed.train \\
        --stage pts \\
        --checkpoint runs/game_q4/best.pth \\
        --lmbda 0.015 \\
        --dataset /dpl/datasets/vimeo_septuplet/sequences \\
        --cuda

    python -m proposed.train \\
        --stage finetune \\
        --checkpoint runs/game_q4/pruned.pth \\
        --lmbda 0.015 \\
        --dataset /dpl/datasets/vimeo_septuplet/sequences \\
        --epochs 20 \\
        --save_dir runs/finetune_q4 \\
        --cuda

Lambda values matching CompressAI cheng2020-attn quality levels (exact values used during pretraining):
    quality 1 → lmbda = 0.0016  (N=128)
    quality 2 → lmbda = 0.0032  (N=128)
    quality 3 → lmbda = 0.0075  (N=128)
    quality 4 → lmbda = 0.015   (N=192)
    quality 5 → lmbda = 0.030   (N=192)
    quality 6 → lmbda = 0.045   (N=192)

Note on training conditions (following Cheng et al., 2020):
    dataset: Vimeo90K (or Open Images as substitute)
    patch:   256×256 random crop
    batch:   16, LR 1e-4, ReduceLROnPlateau(factor=0.5)
    steps:   ~1-2M for stage 2 (game), ~200K for stage 4 (finetune)
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import sys

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

import wandb

from compressai.losses import RateDistortionLoss

from .model import GamePrunableCheng2020Attn
from .pruner import GamePruner
from .pts import search_threshold, evaluate_rd


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class FlatImageFolder(Dataset):
    """
    Loads images from a directory, recursively (supports nested structures
    like Vimeo90K: sequences/00001/0001/im1.png as well as flat dirs).

    If a path list file (e.g. sep_trainlist.txt) is given, only those paths
    are loaded, resolved relative to `root`.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root: str, transform=None, path_list: str = None):
        if path_list is not None:
            # Vimeo90K-style list file: each line is a relative path like
            # "00001/0001" (directory) — expand to all images inside
            self.paths = []
            with open(path_list) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = os.path.join(root, line)
                    if os.path.isdir(d):
                        for fname in sorted(os.listdir(d)):
                            if os.path.splitext(fname)[1].lower() in self.EXTENSIONS:
                                self.paths.append(os.path.join(d, fname))
                    elif os.path.isfile(d) and os.path.splitext(d)[1].lower() in self.EXTENSIONS:
                        self.paths.append(d)
        else:
            self.paths = []
            for dirpath, _, filenames in os.walk(root):
                for f in sorted(filenames):
                    if os.path.splitext(f)[1].lower() in self.EXTENSIONS:
                        self.paths.append(os.path.join(dirpath, f))
            self.paths.sort()
        if not self.paths:
            raise FileNotFoundError(f"No images found in {root}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


def _find_vimeo_lists(dataset_root: str):
    """Return (train_list, test_list) paths if this looks like Vimeo90K."""
    train_list = os.path.join(dataset_root, "..", "sep_trainlist.txt")
    test_list  = os.path.join(dataset_root, "..", "sep_testlist.txt")
    train_list = os.path.normpath(train_list)
    test_list  = os.path.normpath(test_list)
    if os.path.isfile(train_list) and os.path.isfile(test_list):
        return train_list, test_list
    return None, None


def make_dataloaders(args) -> tuple[DataLoader, DataLoader]:
    patch = args.patch_size
    train_tf = transforms.Compose([
        transforms.RandomCrop(patch),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.CenterCrop(patch),
        transforms.ToTensor(),
    ])

    # Detect Vimeo90K official split
    train_list, test_list = _find_vimeo_lists(args.dataset)
    if train_list is not None:
        print(f"[Dataset] Vimeo90K split detected")
        print(f"  train list: {train_list}")
        print(f"  test  list: {test_list}")
        train_ds = FlatImageFolder(args.dataset, transform=train_tf, path_list=train_list)
        val_ds   = FlatImageFolder(args.dataset, transform=val_tf,   path_list=test_list)
        # Subsample val to keep it manageable
        val_indices = list(range(0, len(val_ds), max(1, len(val_ds) // args.val_size)))
        val_ds = torch.utils.data.Subset(val_ds, val_indices)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=args.cuda,
            drop_last=True,
        )
    else:
        # Generic flat / nested directory: simple index-based split
        full_ds = FlatImageFolder(args.dataset, transform=None)
        n_val   = min(args.val_size, len(full_ds) // 10)
        n_train = len(full_ds) - n_val
        train_ds = FlatImageFolder(args.dataset, transform=train_tf)
        val_ds_full = FlatImageFolder(args.dataset, transform=val_tf)
        val_ds  = torch.utils.data.Subset(val_ds_full, list(range(n_train, n_train + n_val)))
        train_loader = DataLoader(
            torch.utils.data.Subset(train_ds, list(range(n_train))),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=args.cuda,
            drop_last=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=args.cuda,
    )
    print(f"[Dataset] train={len(train_loader.dataset)}  val={len(val_ds)}")
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

class AverageMeter:
    def __init__(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state: dict, is_best: bool, path: str) -> None:
    torch.save(state, path)
    if is_best:
        best_path = os.path.join(os.path.dirname(path), "best.pth")
        shutil.copyfile(path, best_path)


def configure_net_aux_optimizers(model, args):
    """
    Return (net_optimizer, aux_optimizer) — _s_y excluded from both.

    CompressAI's net_aux_optimizer separates by '.quantiles' suffix only, so
    _s_y would land in the net group. We build the groups manually instead.
    """
    aux_params = [p for n, p in model.named_parameters() if n.endswith(".quantiles")]
    net_params  = [p for n, p in model.named_parameters()
                   if not n.endswith(".quantiles") and n != "_s_y"]
    net_opt = optim.Adam(net_params, lr=args.lr)
    aux_opt = optim.Adam(aux_params, lr=args.aux_lr)
    return net_opt, aux_opt


def _init_wandb(args, stage_name: str) -> None:
    """Initialise a wandb run for one training stage."""
    if args.no_wandb:
        return
    q = getattr(args, "pretrained_quality", None)
    run_name = args.wandb_name or f"{stage_name}_q{q}_lmbda{args.lmbda}"
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        resume="allow",
    )
    # Separate x-axes: per-step metrics for train, per-epoch for val
    wandb.define_metric("train/step")
    wandb.define_metric("train/*", step_metric="train/step")
    wandb.define_metric("epoch")
    wandb.define_metric("val/*",   step_metric="epoch")
    wandb.define_metric("game/*",  step_metric="epoch")


# ---------------------------------------------------------------------------
# Stage 2: Game-based importance learning
# ---------------------------------------------------------------------------

def train_game_epoch(
    model: GamePrunableCheng2020Attn,
    criterion: RateDistortionLoss,
    loader: DataLoader,
    net_opt: optim.Optimizer,
    aux_opt: optim.Optimizer,
    game_pruner: GamePruner,
    epoch: int,
    clip_max_norm: float,
    net_params: list,
    global_step: int,
    log_interval: int = 50,
) -> int:
    """Returns the global_step count after this epoch."""
    model.train()
    device = next(model.parameters()).device

    loss_m = AverageMeter()
    bpp_m = AverageMeter()
    mse_m = AverageMeter()
    sparsity_m = AverageMeter()

    for i, images in enumerate(loader):
        images = images.to(device)

        # --- Zero gradients for net and aux (but NOT for _s_y) ---
        net_opt.zero_grad()
        aux_opt.zero_grad()

        # Manually zero _s_y grad so we get a fresh gradient this step
        if model._s_y.grad is not None:
            model._s_y.grad.zero_()

        # --- Forward + backward ---
        out = model(images)
        rd_out = criterion(out, images)
        rd_out["loss"].backward()

        # Save _s_y.grad before net_opt.step() (which may zero_grad again)
        if model._s_y.grad is not None:
            s_grad = model._s_y.grad.detach().clone()
        else:
            s_grad = None

        # --- Update network weights ---
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(net_params, clip_max_norm)
        net_opt.step()

        # --- Update entropy bottleneck ---
        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_opt.step()

        # --- Game: update participation scores ---
        if s_grad is not None and "y_raw" in out:
            game_pruner.step(s_grad, out["y_raw"])

        # --- Logging ---
        loss_m.update(rd_out["loss"].item())
        bpp_m.update(rd_out["bpp_loss"].item())
        mse_m.update(rd_out["mse_loss"].item())
        sparsity_m.update(game_pruner.model.sparsity_summary()["sparsity"])
        global_step += 1

        if i % log_interval == 0:
            print(
                f"[Train {epoch}] {i}/{len(loader)}"
                f"  loss={loss_m.avg:.4f}"
                f"  bpp={bpp_m.avg:.4f}"
                f"  mse={mse_m.avg:.5f}"
                f"  sparsity={sparsity_m.avg:.3f}"
                f"  active={model.n_active():d}"
            )
            if wandb.run is not None:
                wandb.log({
                    "train/loss":     loss_m.avg,
                    "train/bpp":      bpp_m.avg,
                    "train/mse":      mse_m.avg,
                    "train/sparsity": sparsity_m.avg,
                    "train/active":   model.n_active(),
                    "train/lr":       net_opt.param_groups[0]["lr"],
                    "train/step":     global_step,
                })

    return global_step


def validate(
    model: GamePrunableCheng2020Attn,
    criterion: RateDistortionLoss,
    loader: DataLoader,
    epoch: int,
) -> float:
    model.eval()
    device = next(model.parameters()).device
    loss_m = AverageMeter()
    bpp_m = AverageMeter()
    mse_m = AverageMeter()

    with torch.no_grad():
        for images in loader:
            images = images.to(device)
            out = model(images)
            rd_out = criterion(out, images)
            loss_m.update(rd_out["loss"].item())
            bpp_m.update(rd_out["bpp_loss"].item())
            mse_m.update(rd_out["mse_loss"].item())

    summ = model.sparsity_summary()
    print(
        f"[Val   {epoch}]"
        f"  loss={loss_m.avg:.4f}"
        f"  bpp={bpp_m.avg:.4f}"
        f"  mse={mse_m.avg:.5f}"
        f"  active={summ['n_active']:d}"
        f"  sparsity={summ['sparsity']:.3f}"
    )

    if wandb.run is not None:
        s = model._s_y.detach().cpu()
        wandb.log({
            "val/loss":      loss_m.avg,
            "val/bpp":       bpp_m.avg,
            "val/mse":       mse_m.avg,
            "game/active":   summ["n_active"],
            "game/sparsity": summ["sparsity"],
            "game/s_y_mean": summ["s_mean"],
            "game/s_y_min":  summ["s_min"],
            "game/s_y_max":  summ["s_max"],
            "game/s_y_hist": wandb.Histogram(s.numpy()),
            "epoch":         epoch,
        })

    return loss_m.avg


def run_game_stage(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    _init_wandb(args, "game")

    # --- Model ---
    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device)
        sd = ckpt["state_dict"]
        N = sd["g_a.0.conv1.weight"].shape[0] if "g_a.0.conv1.weight" in sd else args.N
        model = GamePrunableCheng2020Attn(N=N)
        model.load_state_dict(sd)
        print(f"  Loaded N={N} from checkpoint")
    elif args.pretrained_quality:
        model = GamePrunableCheng2020Attn.from_pretrained(
            quality=args.pretrained_quality, metric=args.pretrained_metric
        )
    else:
        raise ValueError("Provide --checkpoint or --pretrained_quality for game stage")
    model = model.to(device)

    # --- Optimizers (exclude _s_y) ---
    net_opt, aux_opt = configure_net_aux_optimizers(model, args)
    net_params = [p for n, p in model.named_parameters()
                  if not n.endswith(".quantiles") and n != "_s_y"]
    lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(net_opt, "min", patience=5)

    criterion = RateDistortionLoss(lmbda=args.lmbda)

    game_pruner = GamePruner(
        model,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        eta=args.eta,
        eta_s=args.eta_s,
    )

    # --- Data ---
    train_loader, val_loader = make_dataloaders(args)

    os.makedirs(args.save_dir, exist_ok=True)
    last_epoch = 0
    global_step = 0

    if args.checkpoint:
        last_epoch = ckpt.get("epoch", -1) + 1
        global_step = ckpt.get("global_step", 0)
        if "optimizer" in ckpt:
            net_opt.load_state_dict(ckpt["optimizer"])
        if "aux_optimizer" in ckpt:
            aux_opt.load_state_dict(ckpt["aux_optimizer"])
        if "lr_scheduler" in ckpt:
            lr_scheduler.load_state_dict(ckpt["lr_scheduler"])

    best_loss = float("inf")
    for epoch in range(last_epoch, last_epoch + args.epochs):
        print(f"\nEpoch {epoch}  LR={net_opt.param_groups[0]['lr']:.2e}")
        global_step = train_game_epoch(
            model, criterion, train_loader, net_opt, aux_opt, game_pruner,
            epoch, args.clip_max_norm, net_params, global_step,
            log_interval=args.log_interval,
        )
        val_loss = validate(model, criterion, val_loader, epoch)
        lr_scheduler.step(val_loss)

        is_best = val_loss < best_loss
        best_loss = min(val_loss, best_loss)

        ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch:04d}.pth")
        save_checkpoint(
            {
                "epoch": epoch,
                "global_step": global_step,
                "state_dict": model.state_dict(),
                "loss": val_loss,
                "optimizer": net_opt.state_dict(),
                "aux_optimizer": aux_opt.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "args": vars(args),
            },
            is_best,
            ckpt_path,
        )

        summ = model.sparsity_summary()
        print(f"  Sparsity summary: {summ}")

    print(f"\nGame stage done. Best val loss: {best_loss:.5f}")
    print(f"Final sparsity: {model.sparsity_summary()}")


# ---------------------------------------------------------------------------
# Stage 3: PTS threshold search
# ---------------------------------------------------------------------------

def run_pts_stage(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    if not args.checkpoint:
        raise ValueError("--checkpoint required for pts stage")

    _init_wandb(args, "pts")

    ckpt = torch.load(args.checkpoint, map_location=device)
    sd = ckpt["state_dict"]
    N = sd["g_a.0.conv1.weight"].shape[0] if "g_a.0.conv1.weight" in sd else args.N
    model = GamePrunableCheng2020Attn(N=N)
    model.load_state_dict(sd)
    model = model.to(device)
    model.eval()

    _, val_loader = make_dataloaders(args)

    best_eps, results = search_threshold(
        model, val_loader, args.lmbda, device,
        n_candidates=args.pts_candidates,
        verbose=True,
    )

    # Log PTS sweep as a wandb Table
    if wandb.run is not None:
        table = wandb.Table(columns=["eps", "active", "bpp", "psnr_dB", "rd_loss"])
        for eps, bpp, psnr, rd in results:
            n_active = int((model.s_y.detach().cpu() >= max(eps, 1e-3)).sum().item())
            table.add_data(round(eps, 4), n_active, round(bpp, 5),
                           round(psnr, 3), round(rd, 6))
        wandb.log({"pts/sweep": table, "pts/best_eps": best_eps})

    print(f"\nApplying threshold ε={best_eps:.4f}")
    model.apply_threshold(best_eps)
    summ = model.sparsity_summary()
    print(f"After thresholding: {summ}")

    if wandb.run is not None:
        wandb.log({
            "pts/n_pruned":  summ["n_total"] - summ["n_active"],
            "pts/n_active":  summ["n_active"],
            "pts/sparsity":  summ["sparsity"],
        })

    out_path = os.path.join(os.path.dirname(args.checkpoint), "pruned.pth")
    torch.save({
        "state_dict": model.state_dict(),
        "threshold": best_eps,
        "pts_results": results,
        "sparsity_summary": summ,
        "args": vars(args),
    }, out_path)
    print(f"Pruned model saved to {out_path}")


# ---------------------------------------------------------------------------
# Stage 4: Finetune after pruning
# ---------------------------------------------------------------------------

def run_finetune_stage(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    if not args.checkpoint:
        raise ValueError("--checkpoint required for finetune stage")

    _init_wandb(args, "finetune")

    ckpt = torch.load(args.checkpoint, map_location=device)
    sd = ckpt["state_dict"]
    N = sd["g_a.0.conv1.weight"].shape[0] if "g_a.0.conv1.weight" in sd else args.N
    model = GamePrunableCheng2020Attn(N=N)
    model.load_state_dict(sd)
    model = model.to(device)

    # Freeze participation scores during finetune — they are already at 0 or 1
    model._s_y.requires_grad_(False)

    net_opt, aux_opt = configure_net_aux_optimizers(model, args)
    net_params = [p for n, p in model.named_parameters()
                  if not n.endswith(".quantiles") and n != "_s_y"]
    lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(net_opt, "min", patience=3)
    criterion = RateDistortionLoss(lmbda=args.lmbda)

    train_loader, val_loader = make_dataloaders(args)
    os.makedirs(args.save_dir, exist_ok=True)

    global_step = 0
    best_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        loss_m = AverageMeter()
        bpp_m  = AverageMeter()
        mse_m  = AverageMeter()
        print(f"\nFinetune epoch {epoch}  LR={net_opt.param_groups[0]['lr']:.2e}")

        for i, images in enumerate(train_loader):
            images = images.to(device)
            net_opt.zero_grad()
            aux_opt.zero_grad()

            out = model(images)
            rd_out = criterion(out, images)
            rd_out["loss"].backward()
            if args.clip_max_norm > 0:
                torch.nn.utils.clip_grad_norm_(net_params, args.clip_max_norm)
            net_opt.step()

            aux_loss = model.aux_loss()
            aux_loss.backward()
            aux_opt.step()

            loss_m.update(rd_out["loss"].item())
            bpp_m.update(rd_out["bpp_loss"].item())
            mse_m.update(rd_out["mse_loss"].item())
            global_step += 1

            if i % args.log_interval == 0:
                print(f"  [{i}/{len(train_loader)}] loss={loss_m.avg:.4f}"
                      f"  bpp={bpp_m.avg:.4f}  mse={mse_m.avg:.5f}")
                if wandb.run is not None:
                    wandb.log({
                        "train/loss": loss_m.avg,
                        "train/bpp":  bpp_m.avg,
                        "train/mse":  mse_m.avg,
                        "train/lr":   net_opt.param_groups[0]["lr"],
                        "train/step": global_step,
                    })

        val_loss = validate(model, criterion, val_loader, epoch)
        lr_scheduler.step(val_loss)

        is_best = val_loss < best_loss
        best_loss = min(val_loss, best_loss)

        ckpt_path = os.path.join(args.save_dir, f"finetune_{epoch:04d}.pth")
        save_checkpoint(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "loss": val_loss,
                "optimizer": net_opt.state_dict(),
                "aux_optimizer": aux_opt.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
            },
            is_best,
            ckpt_path,
        )

    print(f"\nFinetune done. Best val loss: {best_loss:.5f}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args(argv):
    p = argparse.ArgumentParser(
        description="RD-Aware Equilibrium Pruning for LIC (cheng2020-attn)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Stage
    p.add_argument("--stage", choices=["game", "pts", "finetune"], required=True)

    # Model
    p.add_argument("--N", type=int, default=192, help="Number of latent channels")
    p.add_argument("--pretrained_quality", type=int, default=None,
                   choices=[1, 2, 3, 4, 5, 6],
                   help="Load CompressAI pretrained cheng2020-attn quality")
    p.add_argument("--pretrained_metric", default="mse", choices=["mse", "ms-ssim"])
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to checkpoint (.pth)")

    # Data
    p.add_argument("--dataset", type=str, required=True,
                   help="Path to flat image directory")
    p.add_argument("--patch_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--test_batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--val_size", type=int, default=2000,
                   help="Number of images reserved for validation")

    # Training
    p.add_argument("--lmbda", type=float, default=0.0075,
                   help="RD tradeoff λ (R + λ·255²·MSE) — must match pretrained quality level")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--aux_lr", type=float, default=1e-3)
    p.add_argument("--clip_max_norm", type=float, default=1.0)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--save_dir", type=str, default="runs/proposed")
    p.add_argument("--log_interval", type=int, default=50)

    # Game pruner hyperparameters
    p.add_argument("--alpha", type=float, default=1.0,
                   help="Benefit scaling (reward sensitivity)")
    p.add_argument("--beta", type=float, default=0.05,
                   help="L2 magnitude cost coefficient")
    p.add_argument("--gamma", type=float, default=0.005,
                   help="L1 sparsity pressure")
    p.add_argument("--eta", type=float, default=0.001,
                   help="Feature competition strength")
    p.add_argument("--eta_s", type=float, default=0.001,
                   help="Step size for s_y updates")

    # PTS
    p.add_argument("--pts_candidates", type=int, default=40,
                   help="Number of threshold candidates in PTS search")

    # wandb
    p.add_argument("--wandb_project", type=str, default="lic-pruning",
                   help="W&B project name")
    p.add_argument("--wandb_name", type=str, default=None,
                   help="W&B run name (auto-generated if omitted)")
    p.add_argument("--no_wandb", action="store_true",
                   help="Disable W&B logging")

    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])

    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)

    if args.stage == "game":
        run_game_stage(args)
    elif args.stage == "pts":
        run_pts_stage(args)
    elif args.stage == "finetune":
        run_finetune_stage(args)

    if wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
