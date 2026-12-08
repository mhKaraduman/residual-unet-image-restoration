"""Baseline Convolutional Autoencoder without skip or residual connections.

Designed as an ablation baseline matching the 3-level channel capacity
(64 -> 128 -> 256 -> 512) of Residual U-Net while reconstructing the clean
image strictly through the spatial bottleneck without encoder-decoder skip links.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two consecutive (Conv3x3 -> BatchNorm2d -> LeakyReLU) layers."""

    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlockAE(nn.Module):
    """Checkerboard-free bilinear upsampling followed by feature refinement."""

    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )
        self.conv = ConvBlock(out_channels, out_channels, negative_slope=negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class BaselineAE(nn.Module):
    """3-level Convolutional Autoencoder (64 -> 128 -> 256 -> 512) without skip links."""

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

        # Encoder (3 downsampling stages)
        self.enc1 = ConvBlock(in_channels, f1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = ConvBlock(f1, f2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = ConvBlock(f2, f3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = ConvBlock(f3, bottleneck_channels)

        # Decoder (no skip connections)
        self.dec3 = UpBlockAE(bottleneck_channels, f3)
        self.dec2 = UpBlockAE(f3, f2)
        self.dec1 = UpBlockAE(f2, f1)

        # Direct RGB reconstruction head mapped to [0, 1]
        self.out_head = nn.Sequential(
            nn.Conv2d(f1, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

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

        e1 = self.pool1(self.enc1(x_pad))
        e2 = self.pool2(self.enc2(e1))
        e3 = self.pool3(self.enc3(e2))

        b = self.bottleneck(e3)

        d3 = self.dec3(b)
        d2 = self.dec2(d3)
        d1 = self.dec1(d2)

        out = self.out_head(d1)
        return out[:, :, :orig_h, :orig_w]


def count_parameters(model: nn.Module) -> int:
    """Returns total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BaselineAE().to(device)
    model.eval()

    dummy_input = torch.rand(1, 3, 128, 128, device=device)
    with torch.no_grad():
        dummy_output = model(dummy_input)

    assert dummy_output.shape == dummy_input.shape, (
        f"Expected shape {dummy_input.shape}, got {dummy_output.shape}"
    )
    params = count_parameters(model)
    print("=== BaselineAE Verification ===")
    print(f"Device          : {device}")
    print(f"Input Shape     : {tuple(dummy_input.shape)}")
    print(f"Output Shape    : {tuple(dummy_output.shape)}")
    print(f"Output Range    : [{dummy_output.min().item():.4f}, {dummy_output.max().item():.4f}]")
    print(f"Trainable Params: {params:,} ({params / 1e6:.2f} M)")
