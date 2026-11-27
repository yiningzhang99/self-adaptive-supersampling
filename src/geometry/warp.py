"""Motion-vector warping.  [Mercier: bilinear re-projection of the previous output]

MV convention (docs/interface.md): canonical MVs point current -> previous,
prev_pos = cur_pos + mv(cur_pos), in pixels of the grid they are defined on.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .sampling import pixel_centers


def upsample_mv(mv_lr: torch.Tensor, scale: int) -> torch.Tensor:
    """LR motion vectors -> HR grid (nearest neighbour; units rescaled to HR pixels).

    Nearest (not bilinear) so MVs are never averaged across object boundaries.

    Args:
        mv_lr (B, 2, h, w): MVs in LR pixels.
        scale: HR / LR factor.
    Returns:
        mv_hr (B, 2, H, W): MVs in HR pixels.
    """
    return F.interpolate(mv_lr, scale_factor=scale, mode="nearest") * scale


def sample_at(img: torch.Tensor, pos: torch.Tensor, mode: str = "bilinear"):
    """Sample `img` at continuous pixel positions (grid_sample wrapper, align_corners=False).

    Args:
        img (B, C, H, W): source image.
        pos (B, 2, h, w): (x, y) positions in img's pixel units (centres at +0.5).
        mode: 'bilinear' or 'nearest'.
    Returns:
        out    (B, C, h, w): sampled values (border-padded outside the image).
        inside (B, 1, h, w): 1 where pos lies inside the image.
    """
    H, W = img.shape[-2:]
    gx = pos[:, 0] / W * 2.0 - 1.0
    gy = pos[:, 1] / H * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).to(img.dtype)
    out = F.grid_sample(img, grid, mode=mode, padding_mode="border", align_corners=False)
    inside = ((pos[:, 0] >= 0) & (pos[:, 0] < W) & (pos[:, 1] >= 0) & (pos[:, 1] < H))
    return out, inside.unsqueeze(1).to(img.dtype)


def backward_warp(img_prev: torch.Tensor, mv: torch.Tensor, mode: str = "bilinear"):
    """[Mercier] Warp the previous frame's image into the current frame.

    out(p) = img_prev(p + mv(p)) for every current pixel centre p.

    Args:
        img_prev (B, C, H, W): previous-frame image (HR output, features, depth, ...).
        mv       (B, 2, H, W): canonical MVs on the same grid, in its pixel units.
        mode: 'bilinear' for colour/features, 'nearest' for depth.
    Returns:
        warped (B, C, H, W): img_prev re-aligned to the current frame.
        inside (B, 1, H, W): 1 where p + mv lies inside the previous image.
    """
    b, _, H, W = img_prev.shape
    prev_pos = pixel_centers(b, H, W, mv.device, mv.dtype) + mv
    return sample_at(img_prev, prev_pos, mode)
