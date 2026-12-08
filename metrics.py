"""Tensor-based image quality assessment metrics (PSNR and SSIM).

Designed for normalized RGB tensors in [0.0, 1.0] with shapes (B, C, H, W)
or (C, H, W). Includes a differentiable SSIM tensor computation carried out
in float32 for numerical stability under Automatic Mixed Precision (AMP).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

# Cache 2D Gaussian windows keyed by (window_size, sigma, channels, device_str, dtype)
_WINDOW_CACHE: Dict[Tuple[int, float, int, str, torch.dtype], torch.Tensor] = {}


def _ensure_4d(tensor: torch.Tensor) -> torch.Tensor:
    """Normalizes (C, H, W) or (B, C, H, W) tensor to 4D (B, C, H, W)."""
    if tensor.ndim == 3:
        return tensor.unsqueeze(0)
    if tensor.ndim == 4:
        return tensor
    raise ValueError(f"Expected 3D (C,H,W) or 4D (B,C,H,W) tensor, got shape {tuple(tensor.shape)}.")


def _get_gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Creates or fetches a cached 2D separable Gaussian kernel for depthwise conv2d."""
    key = (window_size, sigma, channels, str(device), dtype)
    cached = _WINDOW_CACHE.get(key)
    if cached is not None:
        return cached

    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g_1d = torch.exp(-(coords**2) / (2.0 * (sigma**2)))
    g_1d = g_1d / g_1d.sum()

    g_2d = torch.outer(g_1d, g_1d)
    window = g_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, window_size, window_size).contiguous()
    _WINDOW_CACHE[key] = window
    return window


def compute_ssim_tensor(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Differentiable mean SSIM computation in float32 (safe under AMP autocast).

    Args:
        pred: Predicted tensor in [0, 1] of shape (B, C, H, W) or (C, H, W).
        target: Ground-truth tensor in [0, 1] of matching shape.
        window_size: Odd Gaussian filter size (default: 11).
        sigma: Standard deviation of Gaussian filter (default: 1.5).
        data_range: Dynamic range of pixel values (default: 1.0).

    Returns:
        Scalar differentiable torch.Tensor containing batch-averaged SSIM in [-1, 1].
    """
    pred_4d = _ensure_4d(pred).float()
    target_4d = _ensure_4d(target).float()

    if pred_4d.shape != target_4d.shape:
        raise ValueError(
            f"Shape mismatch between pred {tuple(pred_4d.shape)} and target {tuple(target_4d.shape)}."
        )

    _, channels, h, w = pred_4d.shape
    eff_win = min(window_size, h, w)
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)

    window = _get_gaussian_window(
        window_size=eff_win,
        sigma=sigma,
        channels=channels,
        device=pred_4d.device,
        dtype=torch.float32,
    )
    pad = eff_win // 2

    mu_x = F.conv2d(pred_4d, window, padding=pad, groups=channels)
    mu_y = F.conv2d(target_4d, window, padding=pad, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = torch.clamp(
        F.conv2d(pred_4d * pred_4d, window, padding=pad, groups=channels) - mu_x_sq,
        min=0.0,
    )
    sigma_y_sq = torch.clamp(
        F.conv2d(target_4d * target_4d, window, padding=pad, groups=channels) - mu_y_sq,
        min=0.0,
    )
    sigma_xy = F.conv2d(pred_4d * target_4d, window, padding=pad, groups=channels) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)

    ssim_map = numerator / denominator
    # Average over (C, H, W) per sample, then average across batch B
    return ssim_map.mean(dim=(1, 2, 3)).mean()


@torch.no_grad()
def calculate_psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    eps: float = 1e-10,
) -> float:
    """Computes batch-averaged Peak Signal-to-Noise Ratio (PSNR) in dB.

    Args:
        pred: Predicted image tensor in [0, 1], shape (B, C, H, W) or (C, H, W).
        target: Target HR image tensor in [0, 1] of matching shape.
        data_range: Maximum pixel value range (default: 1.0).
        eps: Numerical floor for MSE to avoid infinite PSNR on identical tensors.

    Returns:
        Average PSNR across the batch as a Python float (in dB).
    """
    pred_4d = torch.clamp(_ensure_4d(pred).float(), 0.0, data_range)
    target_4d = torch.clamp(_ensure_4d(target).float(), 0.0, data_range)

    if pred_4d.shape != target_4d.shape:
        raise ValueError(
            f"Shape mismatch between pred {tuple(pred_4d.shape)} and target {tuple(target_4d.shape)}."
        )

    mse_per_image = torch.mean((pred_4d - target_4d) ** 2, dim=(1, 2, 3))
    psnr_per_image = 10.0 * torch.log10((data_range**2) / torch.clamp(mse_per_image, min=eps))
    return float(psnr_per_image.mean().item())


@torch.no_grad()
def calculate_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> float:
    """Computes batch-averaged Structural Similarity Index (SSIM) for [0, 1] tensors.

    Args:
        pred: Predicted image tensor in [0, 1], shape (B, C, H, W) or (C, H, W).
        target: Target HR image tensor in [0, 1] of matching shape.

    Returns:
        Average SSIM across the batch as a Python float.
    """
    pred_clamped = torch.clamp(pred, 0.0, data_range)
    target_clamped = torch.clamp(target, 0.0, data_range)
    ssim_val = compute_ssim_tensor(
        pred=pred_clamped,
        target=target_clamped,
        window_size=window_size,
        sigma=sigma,
        data_range=data_range,
    )
    return float(ssim_val.item())


if __name__ == "__main__":
    ref = torch.rand(2, 3, 128, 128)
    noisy = torch.clamp(ref + 0.05 * torch.randn_like(ref), 0.0, 1.0)
    print(f"Identical -> PSNR: {calculate_psnr(ref, ref):.2f} dB | SSIM: {calculate_ssim(ref, ref):.4f}")
    print(f"Noisy     -> PSNR: {calculate_psnr(noisy, ref):.2f} dB | SSIM: {calculate_ssim(noisy, ref):.4f}")
