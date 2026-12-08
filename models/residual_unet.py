"""Residual U-Net architecture for image deblurring and denoising.

Features:
- 3-level Encoder-Decoder with channel hierarchy: 64 -> 128 -> 256 -> 512
- Conv3x3 + BatchNorm2d + LeakyReLU(0.2) double-convolution blocks
- Multi-scale Concat Skip Connections preserving high-frequency spatial details
- Global Residual Learning: output = clamp(input + residual, 0.0, 1.0)
- Automatic spatial reflect-padding for arbitrary full-resolution inference
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive (Conv3x3 -> BatchNorm2d -> LeakyReLU) layers."""

    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpConcatBlock(nn.Module):
    """Bilinear upsampling + channel reduction, skip concatenation, and DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )
        self.conv = DoubleConv(
            in_channels=out_channels + skip_channels,
            out_channels=out_channels,
            negative_slope=negative_slope,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x)
        merged = torch.cat([x_up, skip], dim=1)
        return self.conv(merged)


class ResidualUNet(nn.Module):
    """3-level Residual U-Net (64 -> 128 -> 256 -> 512) predicting restorative residual."""

    DOWN_FACTOR: int = 8

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        features: Tuple[int, int, int] = (64, 128, 256),
        bottleneck_channels: int = 512,
    ) -> None:
        super().__init__()
        f1, f2, f3 = features

        # Encoder
        self.enc1 = DoubleConv(in_channels, f1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(f1, f2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(f2, f3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = DoubleConv(f3, bottleneck_channels)

        # Decoder with Concat Skip Connections
        self.dec3 = UpConcatBlock(in_channels=bottleneck_channels, skip_channels=f3, out_channels=f3)
        self.dec2 = UpConcatBlock(in_channels=f3, skip_channels=f2, out_channels=f2)
        self.dec1 = UpConcatBlock(in_channels=f2, skip_channels=f1, out_channels=f1)

        # Residual prediction head (unbounded residual added to degraded input)
        self.residual_head = nn.Conv2d(f1, out_channels, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # Near-zero initialization on final residual projection stabilizes early training
        # so initial output starts very close to the degraded input image.
        nn.init.normal_(self.residual_head.weight, mean=0.0, std=1e-3)
        if self.residual_head.bias is not None:
            nn.init.zeros_(self.residual_head.bias)

    def _pad_to_multiple(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Pads spatial dimensions to a multiple of 8 for arbitrary full-res inference."""
        h, w = x.shape[-2:]
        pad_h = (self.DOWN_FACTOR - h % self.DOWN_FACTOR) % self.DOWN_FACTOR
        pad_w = (self.DOWN_FACTOR - w % self.DOWN_FACTOR) % self.DOWN_FACTOR
        if pad_h == 0 and pad_w == 0:
            return x, h, w
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        return F.pad(x, (0, pad_w, 0, pad_h), mode=mode), h, w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad, orig_h, orig_w = self._pad_to_multiple(x)

        # Encoder pass saving skip feature maps
        s1 = self.enc1(x_pad)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))

        # Bottleneck
        b = self.bottleneck(self.pool3(s3))

        # Decoder pass with skip concatenations
        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        residual = self.residual_head(d1)
        residual = residual[:, :, :orig_h, :orig_w]

        # Global Residual Connection
        return torch.clamp(x + residual, 0.0, 1.0)


def count_parameters(model: nn.Module) -> int:
    """Returns total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualUNet().to(device)
    model.eval()

    dummy_input = torch.rand(1, 3, 128, 128, device=device)
    with torch.no_grad():
        dummy_output = model(dummy_input)

    assert dummy_output.shape == dummy_input.shape, (
        f"Expected shape {dummy_input.shape}, got {dummy_output.shape}"
    )
    params = count_parameters(model)
    print("=== ResidualUNet Verification ===")
    print(f"Device          : {device}")
    print(f"Input Shape     : {tuple(dummy_input.shape)}")
    print(f"Output Shape    : {tuple(dummy_output.shape)}")
    print(f"Output Range    : [{dummy_output.min().item():.4f}, {dummy_output.max().item():.4f}]")
    print(f"Trainable Params: {params:,} ({params / 1e6:.2f} M)")
