"""Comparative evaluation script on the test set.

Evaluates:
1. Degraded Input (LR_blur baseline)
2. Baseline Convolutional Autoencoder (`checkpoints/best_ae.pth`)
3. Residual U-Net (`checkpoints/best_unet.pth`)

Outputs:
- Formatted terminal comparison table (Average PSNR, SSIM, Inference Time in ms/img)
- CSV summary at `outputs/evaluation_summary.csv`
- Side-by-side visual comparisons (`Bozuk | AE | ResUNet | Orijinal HR`) under `outputs/comparisons/`
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import DegradationPipeline, PairedImageDataset, list_image_files
from data.prepare_val_test import prepare_split
from metrics import calculate_psnr, calculate_ssim
from models import build_model


def load_trained_model(
    model_name: str,
    ckpt_path: Path,
    device: torch.device,
) -> Optional[nn.Module]:
    """Loads a trained model checkpoint with map_location compatibility."""
    if not ckpt_path.exists():
        print(f"[WARN] Checkpoint not found for '{model_name}' at '{ckpt_path}'. Skipping this model.")
        return None

    model = build_model(model_name).to(device)
    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    # Warmup pass so first-image timing excludes framework initialization overhead
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 128, 128, device=device)
        _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

    return model


@torch.no_grad()
def timed_forward(model: nn.Module, inp: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, float]:
    """Runs model inference and returns (output_tensor, elapsed_milliseconds)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(inp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, elapsed_ms


def tensor_to_rgb_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Converts a (1, 3, H, W) or (3, H, W) tensor in [0, 1] to (H, W, 3) float32 numpy array."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return arr.astype(np.float32, copy=False)


def save_comparison_figure(
    panels: List[Tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Saves a side-by-side horizontal visual comparison figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cols = len(panels)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.2 * n_cols, 4.5), dpi=160)
    if n_cols == 1:
        axes = [axes]

    for ax, (title, img_np) in zip(axes, panels):
        ax.imshow(img_np)
        ax.set_title(title, fontsize=10, fontweight="semibold")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_and_save_table(results: List[Dict[str, object]], csv_path: Path) -> None:
    """Prints formatted evaluation results to stdout and exports CSV."""
    header = f"| {'Method / Model':<24} | {'Avg PSNR (dB)':>14} | {'Avg SSIM':>10} | {'Inference (ms/img)':>18} |"
    sep = "+" + "-" * 26 + "+" + "-" * 16 + "+" + "-" * 12 + "+" + "-" * 20 + "+"

    print("\n" + sep)
    print(header)
    print(sep)
    for row in results:
        time_str = "-" if row["time_ms"] is None else f"{ float(row['time_ms']):.2f} ms"
        print(
            f"| {str(row['method']):<24} "
            f"| {float(row['psnr']):>14.2f} "
            f"| {float(row['ssim']):>10.4f} "
            f"| {time_str:>18} |"
        )
    print(sep + "\n")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "avg_psnr_db", "avg_ssim", "avg_inference_ms"])
        for row in results:
            writer.writerow(
                [
                    row["method"],
                    f"{float(row['psnr']):.4f}",
                    f"{float(row['ssim']):.6f}",
                    "" if row["time_ms"] is None else f"{float(row['time_ms']):.3f}",
                ]
            )
    print(f"[OK] Saved quantitative summary to: {csv_path}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Degraded Input, Baseline AE, and Residual U-Net on Test Set.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("dataset"),
        help="Root dataset directory containing test/HR and test/LR_blur (default: dataset).",
    )
    parser.add_argument(
        "--ae_ckpt",
        type=Path,
        default=Path("checkpoints/best_ae.pth"),
        help="Path to trained Baseline AE checkpoint (default: checkpoints/best_ae.pth).",
    )
    parser.add_argument(
        "--unet_ckpt",
        type=Path,
        default=Path("checkpoints/best_unet.pth"),
        help="Path to trained Residual U-Net checkpoint (default: checkpoints/best_unet.pth).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for comparison visuals and CSV table (default: outputs).",
    )
    parser.add_argument(
        "--max_vis",
        type=int,
        default=20,
        help="Maximum number of side-by-side comparison PNGs to save (0 = save all, default: 20).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed if test/LR_blur needs auto-preparation.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running evaluation on device: {device}")

    test_hr_dir = args.data_dir / "test" / "HR"
    test_lr_dir = args.data_dir / "test" / "LR_blur"

    if not test_hr_dir.exists() or len(list_image_files(test_hr_dir)) == 0:
        raise FileNotFoundError(
            f"No test HR images found in '{test_hr_dir}'. "
            "Populate 'dataset/test/HR' before running evaluate.py."
        )

    if not test_lr_dir.exists() or len(list_image_files(test_lr_dir)) == 0:
        print(f"[INFO] '{test_lr_dir}' is empty; generating deterministic test pairs (seed={args.seed})...")
        prepare_split(
            dataset_root=args.data_dir,
            split="test",
            pipeline=DegradationPipeline(),
            base_seed=args.seed,
            split_offset=200_000,
        )

    test_dataset = PairedImageDataset(lr_dir=test_lr_dir, hr_dir=test_hr_dir, return_filename=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    ae_model = load_trained_model("ae", args.ae_ckpt, device=device)
    unet_model = load_trained_model("unet", args.unet_ckpt, device=device)

    stats = {
        "degraded": {"psnr": 0.0, "ssim": 0.0},
        "ae": {"psnr": 0.0, "ssim": 0.0, "time_ms": 0.0},
        "unet": {"psnr": 0.0, "ssim": 0.0, "time_ms": 0.0},
    }
    num_images = len(test_dataset)
    comparisons_dir = args.output_dir / "comparisons"
    saved_vis = 0

    for lr_img, hr_img, filenames in tqdm(test_loader, desc="Evaluating Test Set", unit="img"):
        filename = filenames[0]
        stem = Path(filename).stem

        lr_dev = lr_img.to(device)
        hr_dev = hr_img.to(device)

        deg_psnr = calculate_psnr(lr_dev, hr_dev)
        deg_ssim = calculate_ssim(lr_dev, hr_dev)
        stats["degraded"]["psnr"] += deg_psnr
        stats["degraded"]["ssim"] += deg_ssim

        panels: List[Tuple[str, np.ndarray]] = [
            (f"Bozuk Girdi\nPSNR: {deg_psnr:.2f} dB | SSIM: {deg_ssim:.4f}", tensor_to_rgb_numpy(lr_dev))
        ]

        if ae_model is not None:
            ae_out, ae_ms = timed_forward(ae_model, lr_dev, device=device)
            ae_psnr = calculate_psnr(ae_out, hr_dev)
            ae_ssim = calculate_ssim(ae_out, hr_dev)
            stats["ae"]["psnr"] += ae_psnr
            stats["ae"]["ssim"] += ae_ssim
            stats["ae"]["time_ms"] += ae_ms
            panels.append(
                (f"Baseline AE\nPSNR: {ae_psnr:.2f} dB | SSIM: {ae_ssim:.4f}", tensor_to_rgb_numpy(ae_out))
            )

        if unet_model is not None:
            unet_out, unet_ms = timed_forward(unet_model, lr_dev, device=device)
            unet_psnr = calculate_psnr(unet_out, hr_dev)
            unet_ssim = calculate_ssim(unet_out, hr_dev)
            stats["unet"]["psnr"] += unet_psnr
            stats["unet"]["ssim"] += unet_ssim
            stats["unet"]["time_ms"] += unet_ms
            panels.append(
                (f"Residual U-Net\nPSNR: {unet_psnr:.2f} dB | SSIM: {unet_ssim:.4f}", tensor_to_rgb_numpy(unet_out))
            )

        panels.append(("Orijinal HR\n(Ground Truth)", tensor_to_rgb_numpy(hr_dev)))

        if args.max_vis == 0 or saved_vis < args.max_vis:
            save_comparison_figure(panels=panels, out_path=comparisons_dir / f"compare_{stem}.png")
            saved_vis += 1

    summary_rows: List[Dict[str, object]] = [
        {
            "method": "Bozuk Girdi (Baseline)",
            "psnr": stats["degraded"]["psnr"] / num_images,
            "ssim": stats["degraded"]["ssim"] / num_images,
            "time_ms": None,
        }
    ]
    if ae_model is not None:
        summary_rows.append(
            {
                "method": "Baseline AE",
                "psnr": stats["ae"]["psnr"] / num_images,
                "ssim": stats["ae"]["ssim"] / num_images,
                "time_ms": stats["ae"]["time_ms"] / num_images,
            }
        )
    if unet_model is not None:
        summary_rows.append(
            {
                "method": "Residual U-Net",
                "psnr": stats["unet"]["psnr"] / num_images,
                "ssim": stats["unet"]["ssim"] / num_images,
                "time_ms": stats["unet"]["time_ms"] / num_images,
            }
        )

    print_and_save_table(results=summary_rows, csv_path=args.output_dir / "evaluation_summary.csv")
    print(f"[OK] Saved {saved_vis} side-by-side comparison image(s) to: {comparisons_dir}")


if __name__ == "__main__":
    main()
