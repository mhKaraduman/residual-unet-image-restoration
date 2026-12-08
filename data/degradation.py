"""Synthetic image degradation module for deblurring and denoising.

Applies realistic directional motion blur, isotropic Gaussian blur, and
mild additive white Gaussian noise (AWGN) to clean high-resolution (HR) images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


def generate_motion_blur_kernel(kernel_size: int, angle: float) -> np.ndarray:
    """Generates a normalized 2D linear motion blur kernel.

    Args:
        kernel_size: Odd integer kernel size (>= 3).
        angle: Motion direction angle in degrees [0, 180).

    Returns:
        2D float32 numpy array of shape (kernel_size, kernel_size) summing to 1.0.
    """
    if kernel_size < 3:
        raise ValueError(f"kernel_size must be >= 3, got {kernel_size}.")
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    kernel[center, :] = 1.0

    rotation_matrix = cv2.getRotationMatrix2D((float(center), float(center)), float(angle), 1.0)
    kernel = cv2.warpAffine(
        kernel,
        rotation_matrix,
        (kernel_size, kernel_size),
        flags=cv2.INTER_LINEAR,
    )

    kernel_sum = float(kernel.sum())
    if kernel_sum <= 1e-8:
        kernel[center, center] = 1.0
        kernel_sum = 1.0

    return kernel / kernel_sum


def apply_motion_blur(image: np.ndarray, kernel_size: int = 11, angle: float = 0.0) -> np.ndarray:
    """Applies directional motion blur to an image.

    Args:
        image: Input RGB image in float32 [0.0, 1.0] (or uint8 [0, 255]).
        kernel_size: Odd kernel length in pixels.
        angle: Motion direction in degrees.

    Returns:
        Motion-blurred image with the same shape and dtype as input.
    """
    kernel = generate_motion_blur_kernel(kernel_size=kernel_size, angle=angle)
    blurred = cv2.filter2D(image, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
    return blurred


def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 7, sigma: float = 1.5) -> np.ndarray:
    """Applies isotropic Gaussian blur to an image.

    Args:
        image: Input RGB image in float32 [0.0, 1.0] (or uint8 [0, 255]).
        kernel_size: Odd Gaussian window size in pixels.
        sigma: Gaussian standard deviation.

    Returns:
        Gaussian-blurred image with the same shape and dtype as input.
    """
    if kernel_size < 3:
        kernel_size = 3
    if kernel_size % 2 == 0:
        kernel_size += 1

    return cv2.GaussianBlur(
        image,
        ksize=(kernel_size, kernel_size),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def apply_gaussian_noise(
    image: np.ndarray,
    sigma: float = 0.015,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Adds zero-mean Gaussian noise to a normalized float32 [0, 1] image.

    Args:
        image: Float32 RGB image in [0.0, 1.0].
        sigma: Noise standard deviation in [0.0, 1.0] scale (e.g. 0.02 ~ 5.1/255).
        rng: Optional NumPy random Generator for deterministic noise synthesis.

    Returns:
        Noisy float32 image clipped to [0.0, 1.0].
    """
    if sigma <= 0.0:
        return np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)

    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(loc=0.0, scale=float(sigma), size=image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32, copy=False) + noise, 0.0, 1.0)


@dataclass
class DegradationConfig:
    """Configuration ranges for stochastic blur and noise synthesis."""

    motion_kernel_choices: Tuple[int, ...] = (7, 9, 11, 13, 15)
    gaussian_kernel_choices: Tuple[int, ...] = (5, 7, 9, 11)
    gaussian_sigma_range: Tuple[float, float] = (0.8, 2.4)
    noise_sigma_range: Tuple[float, float] = (0.004, 0.025)
    noise_prob: float = 0.85
    # Mode probabilities: (motion_blur_only, gaussian_blur_only, combined_blur)
    mode_probs: Tuple[float, float, float] = (0.45, 0.35, 0.20)


class DegradationPipeline:
    """Callable pipeline applying randomized blur + mild Gaussian noise."""

    def __init__(self, config: Optional[DegradationConfig] = None) -> None:
        self.config = config if config is not None else DegradationConfig()
        probs = np.asarray(self.config.mode_probs, dtype=np.float64)
        if probs.shape != (3,) or np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError(f"mode_probs must be 3 non-negative numbers with positive sum, got {probs}.")
        self._mode_probs = probs / probs.sum()

    def __call__(
        self,
        image: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Applies synthetic blur and mild noise to a clean RGB image.

        Supports both float32 images in [0.0, 1.0] and uint8 images in [0, 255],
        returning an array with the same dtype and shape as the input.
        """
        generator = rng if rng is not None else np.random.default_rng()
        is_uint8 = image.dtype == np.uint8

        if is_uint8:
            work = image.astype(np.float32) / 255.0
        else:
            work = np.clip(image.astype(np.float32, copy=False), 0.0, 1.0)

        mode = int(generator.choice(3, p=self._mode_probs))

        if mode == 0:
            # Directional Motion Blur
            k_size = int(generator.choice(self.config.motion_kernel_choices))
            angle = float(generator.uniform(0.0, 180.0))
            work = apply_motion_blur(work, kernel_size=k_size, angle=angle)
        elif mode == 1:
            # Isotropic Gaussian Defocus Blur
            k_size = int(generator.choice(self.config.gaussian_kernel_choices))
            sigma = float(generator.uniform(*self.config.gaussian_sigma_range))
            work = apply_gaussian_blur(work, kernel_size=k_size, sigma=sigma)
        else:
            # Combined Motion Shake + Mild Defocus Blur
            m_size = int(generator.choice(self.config.motion_kernel_choices[:3]))
            angle = float(generator.uniform(0.0, 180.0))
            g_size = int(generator.choice(self.config.gaussian_kernel_choices[:2]))
            g_sigma = float(
                generator.uniform(
                    self.config.gaussian_sigma_range[0],
                    0.5 * (self.config.gaussian_sigma_range[0] + self.config.gaussian_sigma_range[1]),
                )
            )
            work = apply_motion_blur(work, kernel_size=m_size, angle=angle)
            work = apply_gaussian_blur(work, kernel_size=g_size, sigma=g_sigma)

        # Mild Additive White Gaussian Noise
        if float(generator.random()) < self.config.noise_prob:
            noise_sigma = float(generator.uniform(*self.config.noise_sigma_range))
            work = apply_gaussian_noise(work, sigma=noise_sigma, rng=generator)
        else:
            work = np.clip(work, 0.0, 1.0)

        if is_uint8:
            return np.clip(np.round(work * 255.0), 0, 255).astype(np.uint8)
        return work.astype(np.float32, copy=False)
