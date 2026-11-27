"""Sample geometry: where each jittered LR sample lies, and which HR pixel contains it.  [shared]

Used by:
  * the model, step (i) jitter-aware placement           -> place_samples
  * Stage 2, P_{k->t}: look up the HR pixel a sample lands in -> gather_containing
  * the static signal check: average samples per HR pixel  -> accumulate_to_hr

Coordinates follow docs/interface.md: continuous pixel coords, pixel (i, j) covers
[j, j+1) x [i, i+1), centre at (j+0.5, i+0.5); HR coords = scale * LR coords.
Positions are stored as (x, y) in channel 0 / 1.
"""
from __future__ import annotations

import torch


def pixel_centers(b: int, h: int, w: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Centres of an h x w pixel grid.

    Returns:
        pos (B, 2, h, w): (x, y) = (j + 0.5, i + 0.5)
    """
    ys = torch.arange(h, device=device, dtype=dtype) + 0.5
    xs = torch.arange(w, device=device, dtype=dtype) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy]).unsqueeze(0).expand(b, 2, h, w)


def lr_sample_positions(jitter: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Continuous LR position of every jittered sample of a frame.

    Args:
        jitter (B, 2): (jx, jy) offset from the LR pixel centre, LR pixels.
        h, w: LR frame size.
    Returns:
        pos_lr (B, 2, h, w): (x, y) = (j + 0.5 + jx, i + 0.5 + jy), LR pixel units.
    """
    b = jitter.shape[0]
    return pixel_centers(b, h, w, jitter.device, jitter.dtype) + jitter.view(b, 2, 1, 1)


def containing_hr_pixel(pos_lr: torch.Tensor, scale: int, H: int, W: int):
    """Integer HR pixel that contains each LR-space position (floor, not rounding).

    Args:
        pos_lr (B, 2, h, w): positions in LR pixel units.
        scale: HR / LR factor.
        H, W: HR size.
    Returns:
        row, col (B, h, w) long: HR pixel indices (clamped into the image).
        inside  (B, h, w) bool:  False where the position falls outside the HR image.
    """
    x = torch.floor(pos_lr[:, 0] * scale)
    y = torch.floor(pos_lr[:, 1] * scale)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    col = x.clamp(0, W - 1).long()
    row = y.clamp(0, H - 1).long()
    return row, col, inside


def accumulate_to_hr(values: torch.Tensor, pos_lr: torch.Tensor, scale: int, H: int, W: int,
                     weight: torch.Tensor | None = None):
    """Scatter-add LR samples into the HR pixels that contain them.

    Call repeatedly (summing the outputs) to accumulate several frames, e.g. for the
    static signal check. Computed in float32.

    Args:
        values (B, C, h, w): sample values (e.g. LR color).
        pos_lr (B, 2, h, w): sample positions, LR pixel units.
        scale, H, W: HR factor and size.
        weight (B, 1, h, w) or None: per-sample weight/mask (0 drops a sample).
    Returns:
        sums   (B, C, H, W): weighted sum of samples per HR pixel.
        counts (B, 1, H, W): sum of weights per HR pixel.
    """
    b, c = values.shape[:2]
    row, col, inside = containing_hr_pixel(pos_lr, scale, H, W)
    wgt = inside.float().unsqueeze(1)
    if weight is not None:
        wgt = wgt * weight.float()
    idx = (row * W + col).view(b, 1, -1)                          # (B, 1, h*w)
    sums = torch.zeros(b, c, H * W, device=values.device, dtype=torch.float32)
    counts = torch.zeros(b, 1, H * W, device=values.device, dtype=torch.float32)
    sums.scatter_add_(2, idx.expand(b, c, -1), (values.float() * wgt).view(b, c, -1))
    counts.scatter_add_(2, idx, wgt.view(b, 1, -1))
    return sums.view(b, c, H, W), counts.view(b, 1, H, W)


def place_samples(color: torch.Tensor, jitter: torch.Tensor, scale: int):
    """[Ours] Jitter-aware placement: put each LR sample into the HR pixel it lies in.

    At 2x every LR pixel maps to exactly one HR pixel of its 2x2 block (which one
    depends on the jitter); the other three stay empty (0, mask 0).

    Args:
        color  (B, C, h, w): current LR frame.
        jitter (B, 2): current jitter (jx, jy), LR pixels.
        scale: HR / LR factor.
    Returns:
        placed (B, C, H, W): samples at their HR pixel, 0 elsewhere.
        mask   (B, 1, H, W): 1 where a sample was placed.
    """
    h, w = color.shape[-2:]
    H, W = h * scale, w * scale
    pos = lr_sample_positions(jitter, h, w)
    sums, counts = accumulate_to_hr(color, pos, scale, H, W)
    mask = (counts > 0).float()
    placed = sums / counts.clamp(min=1.0)
    return placed.to(color.dtype), mask.to(color.dtype)


def gather_containing(img_hr: torch.Tensor, pos_lr: torch.Tensor, scale: int):
    """Read, for every LR-space position, the HR pixel that contains it (no interpolation).

    Inverse of place_samples; Stage 2 uses it to build P_{k->t}(H_t).

    Args:
        img_hr (B, C, H, W): HR image (e.g. the prediction H_t).
        pos_lr (B, 2, h, w): positions in LR pixel units (already traced to frame t).
        scale: HR / LR factor.
    Returns:
        values (B, C, h, w): HR pixel values at those positions (differentiable w.r.t. img_hr).
        inside (B, 1, h, w): 1 where the position lies inside the HR image.
    """
    b, c, H, W = img_hr.shape
    h, w = pos_lr.shape[-2:]
    row, col, inside = containing_hr_pixel(pos_lr, scale, H, W)
    idx = (row * W + col).view(b, 1, -1).expand(b, c, -1)
    values = torch.gather(img_hr.reshape(b, c, H * W), 2, idx).view(b, c, h, w)
    return values, inside.unsqueeze(1).to(img_hr.dtype)
