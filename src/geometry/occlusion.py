"""Depth-based validity test.  [Ours: Mercier has no explicit disocclusion mask]

A warped history pixel is trusted only if the surface it came from has (nearly) the
same depth as the surface now visible there. Used by the model (step iii) and by
Stage 2 (V_{k->t}). Depth must be canonical linear depth (docs/interface.md).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .warp import backward_warp


def depth_consistent(depth_cur: torch.Tensor, depth_ref: torch.Tensor, rel_threshold: float) -> torch.Tensor:
    """Relative depth test.

    Args:
        depth_cur (B, 1, ...): depth of the surface visible now.
        depth_ref (B, 1, ...): depth carried over from another frame (same shape).
        rel_threshold: max allowed |d_cur - d_ref| / d_cur.
    Returns:
        ok (B, 1, ...) float: 1 where depths agree.
    """
    return ((depth_cur - depth_ref).abs() <= rel_threshold * depth_cur.abs()).to(depth_cur.dtype)


def history_validity(depth_cur_lr: torch.Tensor, depth_prev_lr: torch.Tensor, mv_hr: torch.Tensor,
                     scale: int, rel_threshold: float = 0.05) -> torch.Tensor:
    """[Ours] Which HR pixels of the warped history can be trusted.

    Args:
        depth_cur_lr  (B, 1, h, w): current depth.
        depth_prev_lr (B, 1, h, w): previous frame's depth.
        mv_hr (B, 2, H, W): canonical MVs on the HR grid (HR pixels), from upsample_mv.
        scale: HR / LR factor.
        rel_threshold: relative depth tolerance.
    Returns:
        valid (B, 1, H, W) float: 1 = history valid; 0 = disoccluded or out of frame.
    """
    d_cur = F.interpolate(depth_cur_lr, scale_factor=scale, mode="nearest")
    d_prev = F.interpolate(depth_prev_lr, scale_factor=scale, mode="nearest")
    # nearest: interpolating depth across an edge would invent surfaces that do not exist
    d_prev_warped, inside = backward_warp(d_prev, mv_hr, mode="nearest")
    return depth_consistent(d_cur, d_prev_warped, rel_threshold) * inside
