"""Non-learned baselines. Owner: B."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bicubic_upsample(color: torch.Tensor, scale: int = 2) -> torch.Tensor:
    """Bicubic upsampling of LR frames (..., 3, h, w) -> (..., 3, H, W), clamped to [0, 1]."""
    lead = color.shape[:-3]
    x = color.reshape(-1, *color.shape[-3:])
    up = F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0, 1)
    return up.reshape(*lead, *up.shape[-3:])
