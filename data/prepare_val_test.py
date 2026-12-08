"""Deterministic one-time degradation script for validation and test splits.

Reads clean images from `dataset/<split>/HR`, applies reproducible motion/Gaussian
blur and mild Gaussian noise using a fixed random seed, and saves lossless PNGs
into `dataset/<split>/LR_blur`.

Usage:
    python -m data.prepare_val_test --dataset-root dataset --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from tqdm import tqdm

# Allow running directly via `python data/prepare_val_test.py` as well as `-m`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import list_image_files
from data.degradation import DegradationPipeline


def prepare_split(
    dataset_root: Path,
    split: str,
    pipeline: DegradationPipeline,
    base_seed: int,
    split_offset: int,
) -> int:
    """Generates deterministic LR_blur images for a single split (e.g., val or test).

    Returns:
        Number of processed images.
    """
    hr_dir = dataset_root / split / "HR"
    lr_dir = dataset_root / split / "LR_blur"

    if not hr_dir.exists():
        print(f"[WARN] Skipping '{split}': HR directory not found at {hr_dir}")
        return 0

    hr_files = list_image_files(hr_dir)
    if not hr_files:
        print(f"[WARN] Skipping '{split}': No supported images found in {hr_dir}")
        return 0

    lr_dir.mkdir(parents=True, exist_ok=True)

    for idx, hr_path in enumerate(tqdm(hr_files, desc=f"Preparing {split}", unit="img")):
        with Image.open(hr_path) as img:
            hr_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

        img_seed = base_seed + split_offset + idx
        rng = np.random.default_rng(img_seed)
        lr_rgb = pipeline(hr_rgb, rng=rng)

        out_path = lr_dir / f"{hr_path.stem}.png"
        Image.fromarray(lr_rgb).save(out_path, format="PNG")

    print(f"[OK] Split '{split}': saved {len(hr_files)} degraded images to {lr_dir} (seed={base_seed})")
    return len(hr_files)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic degraded (LR_blur) images for val and test splits."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset"),
        help="Root dataset directory containing <split>/HR folders (default: dataset).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        help="Dataset splits to process (default: val test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducible degradation (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    pipeline = DegradationPipeline()

    total_processed = 0
    for split_idx, split_name in enumerate(args.splits):
        count = prepare_split(
            dataset_root=args.dataset_root,
            split=split_name,
            pipeline=pipeline,
            base_seed=args.seed,
            split_offset=(split_idx + 1) * 100_000,
        )
        total_processed += count

    if total_processed == 0:
        print(
            "[INFO] No images were processed. Place clean images inside "
            "'dataset/val/HR' and 'dataset/test/HR' and re-run this script."
        )


if __name__ == "__main__":
    main()
