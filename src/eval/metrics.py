"""Image quality metrics. Owner: B (extend with SSIM / LPIPS and the evaluation runner).

All metrics take linear RGB in [0, 1]; predictions are clamped to [0, 1] first.
"""
from __future__ import annotations

import torch


def psnr(pred: torch.Tensor, target: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """PSNR in dB with peak 1.0.

    Args:
        pred, target (..., C, H, W): images in [0, 1].
        reduce: True -> mean of per-image PSNR (scalar); False -> per-image PSNR (...,).
    """
    mse = ((pred.float().clamp(0, 1) - target.float()) ** 2).mean(dim=(-3, -2, -1))
    val = 10.0 * torch.log10(1.0 / mse.clamp(min=1e-10))
    return val.mean() if reduce else val
