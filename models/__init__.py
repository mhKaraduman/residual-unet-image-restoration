"""Model architectures and factory for image deblurring and denoising."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch.nn as nn

if TYPE_CHECKING:
    from models.baseline_ae import BaselineAE, count_parameters
    from models.residual_unet import ResidualUNet


def build_model(model_name: str) -> nn.Module:
    """Instantiates a restoration model by CLI/identifier name ('unet' or 'ae')."""
    key = model_name.strip().lower()
    if key in ("unet", "residual_unet", "resunet"):
        from models.residual_unet import ResidualUNet

        return ResidualUNet()
    if key in ("ae", "baseline_ae", "autoencoder"):
        from models.baseline_ae import BaselineAE

        return BaselineAE()
    raise ValueError(f"Unknown model '{model_name}'. Choose from: 'unet', 'ae'.")


def __getattr__(name: str) -> Any:
    if name in ("BaselineAE", "count_parameters"):
        from models import baseline_ae

        return getattr(baseline_ae, name)
    if name == "ResidualUNet":
        from models.residual_unet import ResidualUNet

        return ResidualUNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaselineAE",
    "ResidualUNet",
    "build_model",
    "count_parameters",
]
