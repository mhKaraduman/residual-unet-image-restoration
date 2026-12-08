"""End-to-end training script for Baseline AE and Residual U-Net.

Features:
- Selectable architecture (`--model unet` or `--model ae`)
- Automatic CUDA / CPU detection with Automatic Mixed Precision (AMP) on CUDA
- AdamW optimizer + CosineAnnealingLR learning rate schedule
- Best validation PSNR checkpointing (`checkpoints/best_{model}.pth`)
- Per-epoch Train/Val Loss and Val PSNR/SSIM curve plotting (`outputs/{model}_training_curves.png`)
- Fast 2-batch CPU verification mode (`--smoke_test`)
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data import (
    DegradationPipeline,
    PairedImageDataset,
    TrainDeblurDataset,
    list_image_files,
    numpy_to_tensor,
    worker_init_fn,
)
from data.prepare_val_test import prepare_split
from losses import CombinedLoss
from metrics import calculate_psnr, calculate_ssim
from models import build_model, count_parameters


def set_seed(seed: int) -> None:
    """Sets global random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_grad_scaler(use_amp: bool):
    """Creates a PyTorch AMP GradScaler without deprecation warnings across PyTorch 2.x."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


class SyntheticSmokeDataset(Dataset):
    """Lightweight deterministic synthetic dataset used by --smoke_test when dataset/ is empty."""

    def __init__(self, num_samples: int = 4, patch_size: int = 128, seed: int = 42) -> None:
        super().__init__()
        pipeline = DegradationPipeline()
        self.pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, patch_size, dtype=np.float32),
            np.linspace(0.0, 1.0, patch_size, dtype=np.float32),
            indexing="ij",
        )
        for idx in range(num_samples):
            rng = np.random.default_rng(seed + idx)
            freq = float(3 + idx * 2)
            r = 0.5 + 0.4 * np.sin(2.0 * np.pi * freq * xx)
            g = 0.5 + 0.4 * np.cos(2.0 * np.pi * freq * yy)
            b = 0.5 + 0.4 * np.sin(2.0 * np.pi * freq * (xx + yy))
            hr = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)
            lr = pipeline(hr, rng=rng)
            self.pairs.append((numpy_to_tensor(lr), numpy_to_tensor(hr)))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.pairs[index]


def build_dataloaders(args: argparse.Namespace, use_cuda: bool) -> Tuple[DataLoader, DataLoader]:
    """Constructs training and validation DataLoaders (with synthetic fallback for --smoke_test)."""
    train_hr_dir = args.data_dir / "train" / "HR"
    val_hr_dir = args.data_dir / "val" / "HR"
    val_lr_dir = args.data_dir / "val" / "LR_blur"

    has_train = train_hr_dir.exists() and len(list_image_files(train_hr_dir)) > 0
    has_val_hr = val_hr_dir.exists() and len(list_image_files(val_hr_dir)) > 0

    if args.smoke_test and (not has_train or not has_val_hr):
        print(
            "[SMOKE TEST] Real dataset not populated yet in "
            f"'{args.data_dir}'; using in-memory synthetic batches (2 batches x 2 samples)."
        )
        smoke_train = SyntheticSmokeDataset(num_samples=4, patch_size=args.patch_size, seed=args.seed)
        smoke_val = SyntheticSmokeDataset(num_samples=2, patch_size=args.patch_size, seed=args.seed + 100)
        train_loader = DataLoader(smoke_train, batch_size=2, shuffle=False, num_workers=0)
        val_loader = DataLoader(smoke_val, batch_size=1, shuffle=False, num_workers=0)
        return train_loader, val_loader

    if not has_train:
        raise FileNotFoundError(
            f"No training HR images found in '{train_hr_dir}'. "
            "Place clean training images there before launching training."
        )
    if not has_val_hr:
        raise FileNotFoundError(
            f"No validation HR images found in '{val_hr_dir}'. "
            "Place clean validation images there before launching training."
        )

    has_val_lr = val_lr_dir.exists() and len(list_image_files(val_lr_dir)) > 0
    if not has_val_lr:
        print(f"[INFO] '{val_lr_dir}' is empty; auto-generating deterministic validation pairs...")
        prepare_split(
            dataset_root=args.data_dir,
            split="val",
            pipeline=DegradationPipeline(),
            base_seed=args.seed,
            split_offset=100_000,
        )

    train_dataset = TrainDeblurDataset(
        hr_dir=train_hr_dir,
        patch_size=args.patch_size,
        augment=True,
        repeats_per_epoch=args.repeats_per_epoch,
    )
    val_dataset = PairedImageDataset(lr_dir=val_lr_dir, hr_dir=val_hr_dir, return_filename=False)

    eff_batch_size = min(args.batch_size, 2) if args.smoke_test else args.batch_size
    eff_workers = 0 if args.smoke_test else args.num_workers

    train_loader = DataLoader(
        train_dataset,
        batch_size=eff_batch_size,
        shuffle=True,
        num_workers=eff_workers,
        pin_memory=use_cuda,
        drop_last=False,
        worker_init_fn=worker_init_fn if eff_workers > 0 else None,
    )
    # batch_size=1 on validation allows arbitrary full-resolution images with differing aspect ratios
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=use_cuda,
    )
    return train_loader, val_loader


def save_training_curves(history: Dict[str, List[float]], model_name: str, out_path: Path) -> None:
    """Plots and saves Train/Val Loss and Val PSNR/SSIM curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    marker = "o" if len(epochs) <= 10 else None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    title_label = "Residual U-Net" if model_name == "unet" else "Baseline Autoencoder"
    fig.suptitle(f"{title_label} — Training & Validation Curves", fontsize=13, fontweight="bold")

    # 1. Combined Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#1f77b4", linewidth=2, marker=marker)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#ff7f0e", linewidth=2, marker=marker)
    axes[0].set_title("L1 + SSIM Combined Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # 2. Validation PSNR
    axes[1].plot(epochs, history["val_psnr"], label="Val PSNR (dB)", color="#2ca02c", linewidth=2, marker=marker)
    axes[1].set_title("Validation PSNR (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    # 3. Validation SSIM
    axes[2].plot(epochs, history["val_ssim"], label="Val SSIM", color="#9467bd", linewidth=2, marker=marker)
    axes[2].set_title("Validation SSIM")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("SSIM")
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    max_batches: Optional[int] = None,
) -> float:
    """Runs one training epoch and returns mean training loss."""
    model.train()
    running_loss = 0.0
    num_samples = 0

    pbar = tqdm(loader, desc=f"Epoch [{epoch}/{total_epochs}] Train", leave=False)
    for batch_idx, (lr_imgs, hr_imgs) in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        lr_imgs = lr_imgs.to(device, non_blocking=True)
        hr_imgs = hr_imgs.to(device, non_blocking=True)
        bsz = lr_imgs.size(0)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds = model(lr_imgs)
            loss = criterion(preds, hr_imgs)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_loss = float(loss.item())
        running_loss += batch_loss * bsz
        num_samples += bsz
        pbar.set_postfix(loss=f"{batch_loss:.4f}")

    return running_loss / max(num_samples, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Evaluates model on validation split and returns (val_loss, val_psnr, val_ssim)."""
    model.eval()
    running_loss = 0.0
    running_psnr = 0.0
    running_ssim = 0.0
    num_samples = 0

    pbar = tqdm(loader, desc=f"Epoch [{epoch}/{total_epochs}] Val  ", leave=False)
    for batch_idx, (lr_imgs, hr_imgs) in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        lr_imgs = lr_imgs.to(device, non_blocking=True)
        hr_imgs = hr_imgs.to(device, non_blocking=True)
        bsz = lr_imgs.size(0)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds = model(lr_imgs)
            loss = criterion(preds, hr_imgs)

        preds_f32 = preds.float()
        hr_f32 = hr_imgs.float()

        running_loss += float(loss.item()) * bsz
        running_psnr += calculate_psnr(preds_f32, hr_f32) * bsz
        running_ssim += calculate_ssim(preds_f32, hr_f32) * bsz
        num_samples += bsz

    denom = max(num_samples, 1)
    return running_loss / denom, running_psnr / denom, running_ssim / denom


def resolve_checkpoint_path(checkpoint_dir: Path, model_name: str, smoke_test: bool) -> Path:
    """Determines checkpoint destination without letting --smoke_test clobber a real model."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    standard_path = checkpoint_dir / f"best_{model_name}.pth"
    if not smoke_test:
        return standard_path

    if standard_path.exists():
        try:
            existing = torch.load(standard_path, map_location="cpu", weights_only=True)
            if isinstance(existing, dict) and not existing.get("smoke_test", False):
                return checkpoint_dir / f"smoke_best_{model_name}.pth"
        except Exception:
            return checkpoint_dir / f"smoke_best_{model_name}.pth"
    return standard_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Baseline AE or Residual U-Net for Image Restoration.")
    parser.add_argument(
        "--model",
        type=str,
        choices=["unet", "ae"],
        default="unet",
        help="Model architecture to train: 'unet' (Residual U-Net) or 'ae' (Baseline Autoencoder).",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30).")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=2e-4, help="Initial learning rate for AdamW (default: 2e-4).")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("dataset"),
        help="Root dataset directory containing train/ and val/ splits (default: dataset).",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run a rapid 2-batch CPU pipeline verification and exit.",
    )
    parser.add_argument("--patch_size", type=int, default=128, help="Random training patch size (default: 128).")
    parser.add_argument(
        "--repeats_per_epoch",
        type=int,
        default=1,
        help="Dataset repeat multiplier per epoch for high-res datasets like DIV2K (default: 1).",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4).")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader worker processes (default: 2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory to save best model weights (default: checkpoints).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save training curves (default: outputs).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    if args.smoke_test:
        device = torch.device("cpu")
        total_epochs = 1
        max_batches: Optional[int] = 2
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        total_epochs = args.epochs
        max_batches = None

    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    model = build_model(args.model).to(device)
    params = count_parameters(model)

    print("=" * 68)
    print(f"Training Model   : {args.model.upper()} ({params:,} trainable params)")
    print(f"Device & AMP     : {device} (AMP enabled: {use_amp})")
    print(f"Epochs / Batch   : {total_epochs} epochs | batch_size={args.batch_size} | patch={args.patch_size}x{args.patch_size}")
    print(f"Optimizer        : AdamW (lr={args.lr}, weight_decay={args.weight_decay}) + CosineAnnealingLR")
    if args.smoke_test:
        print("Mode             : SMOKE TEST (max 2 batches on CPU)")
    print("=" * 68)

    train_loader, val_loader = build_dataloaders(args, use_cuda=(device.type == "cuda"))

    criterion = CombinedLoss(l1_weight=0.85, ssim_weight=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_epochs, 1), eta_min=1e-6
    )
    scaler = create_grad_scaler(use_amp=use_amp)

    ckpt_path = resolve_checkpoint_path(args.checkpoint_dir, args.model, smoke_test=args.smoke_test)
    curves_path = args.output_dir / f"{args.model}_training_curves.png"

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
        "val_ssim": [],
    }
    best_psnr = -float("inf")

    for epoch in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            epoch=epoch,
            total_epochs=total_epochs,
            max_batches=max_batches,
        )
        val_loss, val_psnr, val_ssim = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            epoch=epoch,
            total_epochs=total_epochs,
            max_batches=max_batches,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)

        is_best = val_psnr > best_psnr
        if is_best:
            best_psnr = val_psnr
            torch.save(
                {
                    "model_name": args.model,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_psnr": float(best_psnr),
                    "best_ssim": float(val_ssim),
                    "smoke_test": bool(args.smoke_test),
                },
                ckpt_path,
            )

        save_training_curves(history=history, model_name=args.model, out_path=curves_path)

        tag = " [*BEST*]" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{total_epochs:02d}] "
            f"LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val PSNR: {val_psnr:.2f} dB | "
            f"Val SSIM: {val_ssim:.4f} | "
            f"Time: {elapsed:.1f}s{tag}"
        )

    print("-" * 68)
    print(f"Best Val PSNR : {best_psnr:.2f} dB")
    print(f"Checkpoint    : {ckpt_path}")
    print(f"Curves Saved  : {curves_path}")


if __name__ == "__main__":
    main()
