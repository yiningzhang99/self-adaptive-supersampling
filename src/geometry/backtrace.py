"""Trace future-frame samples back to frame t: P_{k->t} and V_{k->t}.  [Ours, Stage 2]

Stage 2 supervises the prediction H_t with the LR samples of future frames k > t:

    L = sum_k || V_{k->t} * (P_{k->t}(H_t) - I_k) ||^2

For every LR pixel (i, j) of frame k:

    frame k        p_k = (j + 0.5 + jx_k, i + 0.5 + jy_k)          true sample position
       |  (a) mv_k at the LR pixel containing p_k  (for p_k this is exactly pixel (i, j),
       |      whose MV was computed at this very sample -> exact first step)
       v
    frame k-1      p_{k-1} = p_k + mv
       |  (b) depth test: depth_{k-1} at the pixel containing p_{k-1} vs the depth seen in frame k
       |  (c) in-frame test
       |  ... repeat (a)-(c) with mv_{k-1}, ... until frame t
       v
    frame t        p_t      ->  P_{k->t}(H_t) = H_t at the HR pixel containing p_t
                                V_{k->t}      = AND of all (b) and (c) along the path

Design choices:
  * Intermediate steps read the MV of the LR pixel CONTAINING the traced position (no bilinear
    interpolation): interpolating MVs across an object edge would invent motions of no surface.
  * The depth test is applied between consecutive frames (not k vs t directly), so slow depth
    changes (camera moving forward) pass, while a change of surface fails.
  * Correctness relies on the canonical convention (docs/interface.md): jitter is the offset of
    the sample in unjittered screen space and MVs do not contain jitter. Verified on QRISP by
    the warp check (A5) and the static / dynamic signal checks (B5, src/checks/dynamic_signal.py).

Known limitations (also for the report):
  * Depth is LR. When an object edge passes through an LR pixel, the traced position and the
    pixel's own sample can lie on different surfaces; the depth test cannot see this.
    `reject_edges=True` drops samples whose path touches an LR pixel with a depth edge in its
    3x3 neighbourhood (conservative; off by default, to be evaluated in week 2).
  * View-dependent shading (specular, reflections, transparency) changes a surface's colour
    between frames; no geometric test can detect it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .occlusion import depth_consistent
from .sampling import gather_containing, lr_sample_positions


def depth_edge_free(depth: torch.Tensor, rel_threshold: float) -> torch.Tensor:
    """1 where all 8 neighbours of an LR pixel have a consistent depth (no object edge nearby).

    Args:
        depth (B, 1, h, w): linear depth of one frame.
        rel_threshold: relative depth tolerance (same meaning as depth_consistent).
    Returns:
        free (B, 1, h, w) float: 1 = no depth edge in the 3x3 neighbourhood.
    """
    padded = F.pad(depth, (1, 1, 1, 1), mode="replicate")
    d_max = F.max_pool2d(padded, 3, stride=1)
    d_min = -F.max_pool2d(-padded, 3, stride=1)
    return depth_consistent(depth, d_max, rel_threshold) * depth_consistent(depth, d_min, rel_threshold)


@torch.no_grad()
def trace_to_past(pos_k: torch.Tensor, k: int, t: int, mv: torch.Tensor, depth: torch.Tensor,
                  rel_threshold: float = 0.05, reject_edges: bool = False):
    """Trace positions in frame k back to frame t (k > t) through the motion vectors.

    Args:
        pos_k (B, 2, h, w): positions in frame k, LR pixels; usually lr_sample_positions(jitter_k).
        k, t: frame indices along the T axis of `mv` / `depth`; must satisfy k > t.
        mv    (B, T, 2, h, w): canonical MVs of the clip (mv[:, m] maps frame m -> m-1).
        depth (B, T, 1, h, w): canonical linear depth of the clip.
        rel_threshold: relative depth tolerance between consecutive frames.
        reject_edges: also invalidate paths that touch an LR pixel near a depth edge.
    Returns:
        pos_t (B, 2, h, w): traced positions in frame t, LR pixels.
        valid (B, 1, h, w) float: 1 = inside the frame and depth-consistent at every step.
    """
    if k <= t:
        # Hard rule: Stage 2 is supervised only by frames the prediction has not seen.
        raise ValueError(f"trace_to_past needs k > t (got k={k}, t={t})")
    pos = pos_k
    d_seen, valid = gather_containing(depth[:, k], pos, 1)
    if reject_edges:
        valid = valid * gather_containing(depth_edge_free(depth[:, k], rel_threshold), pos, 1)[0]
    for m in range(k, t, -1):                                   # step m -> m-1
        step, _ = gather_containing(mv[:, m], pos, 1)
        pos = pos + step
        d_prev, inside = gather_containing(depth[:, m - 1], pos, 1)
        valid = valid * inside * depth_consistent(d_prev, d_seen, rel_threshold)
        if reject_edges:
            valid = valid * gather_containing(depth_edge_free(depth[:, m - 1], rel_threshold), pos, 1)[0]
        d_seen = d_prev
    return pos, valid


def project_future(pred_hr_t: torch.Tensor, clip: dict, t: int, k: int, scale: int,
                   rel_threshold: float = 0.05, reject_edges: bool = False):
    """P_{k->t}(H_t) and V_{k->t}: the prediction at frame t, read where frame k's samples land.

    Args:
        pred_hr_t (B, 3, H, W): model output at frame t.
        clip: dict with color (B,T,3,h,w), mv (B,T,2,h,w), depth (B,T,1,h,w), jitter (B,T,2).
        t, k: frame indices in the clip, k > t.
        scale: HR / LR factor.
        rel_threshold, reject_edges: see trace_to_past.
    Returns:
        pred_lr (B, 3, h, w): H_t at the HR pixel containing each traced sample
                              (differentiable w.r.t. pred_hr_t).
        valid   (B, 1, h, w): V_{k->t}.
    The target is clip["color"][:, k].
    """
    h, w = clip["color"].shape[-2:]
    pos_k = lr_sample_positions(clip["jitter"][:, k], h, w)
    pos_t, valid = trace_to_past(pos_k, k, t, clip["mv"], clip["depth"], rel_threshold, reject_edges)
    pred_lr, inside = gather_containing(pred_hr_t, pos_t, scale)
    return pred_lr, valid.to(pred_lr.dtype) * inside
