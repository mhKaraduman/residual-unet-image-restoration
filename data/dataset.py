"""PyTorch Dataset definitions for image deblurring and denoising.

- TrainDeblurDataset: Loads clean HR images, extracts random 128x128 patches,
  applies geometric data augmentation (flips & 90-degree rotations), and
  synthesizes blurred/noisy inputs on-the-fly.
- PairedImageDataset: Loads pre-generated deterministic (LR_blur, HR) full-resolution
  image pairs for validation and testing.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.degradation import DegradationPipeline

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def list_image_files(directory: Union[str, Path]) -> List[Path]:
    """Returns a deterministically sorted list of supported image files in a folder."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Image directory does not exist: {dir_path}")

    files = [
        p
        for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort(key=lambda p: p.name)
    return files


def load_rgb_float32(path: Path) -> np.ndarray:
    """Loads an image from disk as an RGB float32 NumPy array in [0.0, 1.0]."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return arr


def numpy_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Converts an (H, W, C) float32 [0, 1] array into a contiguous (C, H, W) tensor."""
    contiguous = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
    return torch.from_numpy(contiguous)


def worker_init_fn(worker_id: int) -> None:
    """Seeds Python and NumPy RNGs uniquely per DataLoader worker for reproducibility."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class TrainDeblurDataset(Dataset):
    """Training dataset with random 128x128 patch extraction and on-the-fly degradation."""

    def __init__(
        self,
        hr_dir: Union[str, Path],
        patch_size: int = 128,
        degradation: Optional[DegradationPipeline] = None,
        augment: bool = True,
        repeats_per_epoch: int = 1,
    ) -> None:
        super().__init__()
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}.")
        if repeats_per_epoch <= 0:
            raise ValueError(f"repeats_per_epoch must be >= 1, got {repeats_per_epoch}.")

        self.hr_dir = Path(hr_dir)
        self.image_paths = list_image_files(self.hr_dir)
        if not self.image_paths:
            raise ValueError(f"No supported images found in training HR directory: {self.hr_dir}")

        self.patch_size = int(patch_size)
        self.degradation = degradation if degradation is not None else DegradationPipeline()
        self.augment = bool(augment)
        self.repeats_per_epoch = int(repeats_per_epoch)

    def __len__(self) -> int:
        return len(self.image_paths) * self.repeats_per_epoch

    def _extract_random_patch(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Extracts a random patch_size x patch_size crop, reflect-padding if smaller."""
        h, w, _ = image.shape
        ps = self.patch_size

        if h < ps or w < ps:
            pad_bottom = max(0, ps - h)
            pad_right = max(0, ps - w)
            image = cv2.copyMakeBorder(
                image,
                top=0,
                bottom=pad_bottom,
                left=0,
                right=pad_right,
                borderType=cv2.BORDER_REFLECT_101,
            )
            h, w, _ = image.shape

        top = int(rng.integers(0, h - ps + 1)) if h > ps else 0
        left = int(rng.integers(0, w - ps + 1)) if w > ps else 0
        return image[top : top + ps, left : left + ps, :]

    @staticmethod
    def _augment_patch(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Applies random flips and 90-degree rotations."""
        if float(rng.random()) < 0.5:
            patch = np.fliplr(patch)
        if float(rng.random()) < 0.5:
            patch = np.flipud(patch)
        rot_k = int(rng.integers(0, 4))
        if rot_k > 0:
            patch = np.rot90(patch, k=rot_k, axes=(0, 1))
        return np.ascontiguousarray(patch, dtype=np.float32)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[index % len(self.image_paths)]
        hr_image = load_rgb_float32(img_path)

        # Derive a worker-aware RNG seed from NumPy's per-worker state
        seed = int(np.random.randint(0, 2**31 - 1))
        rng = np.random.default_rng(seed)

        hr_patch = self._extract_random_patch(hr_image, rng=rng)
        if self.augment:
            hr_patch = self._augment_patch(hr_patch, rng=rng)

        lr_patch = self.degradation(hr_patch, rng=rng)

        return numpy_to_tensor(lr_patch), numpy_to_tensor(hr_patch)


class PairedImageDataset(Dataset):
    """Validation / Test dataset loading fixed pre-generated (LR_blur, HR) pairs."""

    def __init__(
        self,
        lr_dir: Union[str, Path],
        hr_dir: Union[str, Path],
        return_filename: bool = False,
    ) -> None:
        super().__init__()
        self.lr_dir = Path(lr_dir)
        self.hr_dir = Path(hr_dir)
        self.return_filename = bool(return_filename)

        lr_files = list_image_files(self.lr_dir)
        hr_files = list_image_files(self.hr_dir)

        if not hr_files:
            raise ValueError(f"No HR images found in: {self.hr_dir}")
        if not lr_files:
            raise ValueError(
                f"No degraded LR_blur images found in: {self.lr_dir}. "
                f"Run 'python -m data.prepare_val_test' first."
            )

        hr_by_stem: Dict[str, Path] = {p.stem: p for p in hr_files}
        self.pairs: List[Tuple[Path, Path]] = []
        missing_stems: List[str] = []

        for lr_path in lr_files:
            hr_path = hr_by_stem.get(lr_path.stem)
            if hr_path is None:
                missing_stems.append(lr_path.name)
            else:
                self.pairs.append((lr_path, hr_path))

        if missing_stems:
            raise FileNotFoundError(
                f"Could not find matching HR images in {self.hr_dir} for: {missing_stems[:5]}"
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self, index: int
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, str]]:
        lr_path, hr_path = self.pairs[index]
        lr_img = load_rgb_float32(lr_path)
        hr_img = load_rgb_float32(hr_path)

        if lr_img.shape != hr_img.shape:
            raise ValueError(
                f"Shape mismatch between LR ({lr_path.name}: {lr_img.shape}) "
                f"and HR ({hr_path.name}: {hr_img.shape})."
            )

        lr_tensor = numpy_to_tensor(lr_img)
        hr_tensor = numpy_to_tensor(hr_img)

        if self.return_filename:
            return lr_tensor, hr_tensor, hr_path.name
        return lr_tensor, hr_tensor
