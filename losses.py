"""Differentiable composite loss functions for image deblurring and denoising.

Combines pixel-wise L1 reconstruction loss with Structural Similarity (SSIM) loss:
    L_total = alpha * L1(pred, target) + (1 - alpha) * (1 - SSIM(pred, target))
"""

from __future__ import annotations

import torch
import torch.nn as nn

from metrics import compute_ssim_tensor


class SSIMLoss(nn.Module):
    """Differentiable Structural Dissimilarity loss: 1 - SSIM(pred, target)."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ssim_val = compute_ssim_tensor(
            pred=pred,
            target=target,
            window_size=self.window_size,
            sigma=self.sigma,
            data_range=self.data_range,
        )
        return 1.0 - ssim_val


class CombinedLoss(nn.Module):
    """Weighted L1 + (1 - SSIM) loss function (default: 0.85 * L1 + 0.15 * (1 - SSIM))."""

    def __init__(
        self,
        l1_weight: float = 0.85,
        ssim_weight: float = 0.15,
        window_size: int = 11,
        sigma: float = 1.5,
    ) -> None:
        super().__init__()
        if l1_weight < 0.0 or ssim_weight < 0.0 or (l1_weight + ssim_weight) <= 0.0:
            raise ValueError("Loss weights must be non-negative with a positive sum.")

        self.l1_weight = float(l1_weight)
        self.ssim_weight = float(ssim_weight)
        self.l1 = nn.L1Loss()
        self.ssim_loss = SSIMLoss(window_size=window_size, sigma=sigma)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Evaluate loss in float32 for high precision & AMP safety
        pred_f32 = pred.float()
        target_f32 = target.float()
        loss_l1 = self.l1(pred_f32, target_f32)
        loss_ssim = self.ssim_loss(pred_f32, target_f32)
        return self.l1_weight * loss_l1 + self.ssim_weight * loss_ssim


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = CombinedLoss(l1_weight=0.85, ssim_weight=0.15).to(device)
    pred_tensor = torch.rand(2, 3, 128, 128, device=device, requires_grad=True)
    target_tensor = torch.rand(2, 3, 128, 128, device=device)

    loss = criterion(pred_tensor, target_tensor)
    loss.backward()
    assert pred_tensor.grad is not None
    print(f"CombinedLoss ({device}): {loss.item():.4f} | Grad norm: {pred_tensor.grad.norm().item():.4f}")
